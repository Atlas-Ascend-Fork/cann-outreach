/**
 * @file gcd_custom.cpp
 *
 * gcd123 算子 Kernel 侧实现（Ascend C）
 * 功能：out = gcd(self, other)，逐元素求最大公约数（欧几里得算法）
 *   - 输入输出均为 float16、ND 格式
 *   - self 与 other 满足 broadcast 关系（4 维 [N4, N3, N2, N1] 语义）
 *
 * 并行与 tiling 策略：
 *   - 输出按"行"划分（一行 = 最内维 outDim3 个连续元素），行间多核并行
 *   - 核内按 tile 分块（double buffer，三级流水：CopyIn / Compute / CopyOut）
 *
 * 广播处理（行内步长 stride3 ∈ {0, 1}）：
 *   - stride3 = 1：行内连续存储，直接 DataCopy
 *   - stride3 = 0：整行广播（行内所有元素取同一值），读单个标量后标量填充
 */
#include "kernel_operator.h"

constexpr int32_t BUFFER_NUM = 2;          // 每个队列的 Buffer 个数（双 Buffer）
constexpr uint32_t MAX_TILE_LENGTH = 8192; // 单次搬入/计算/搬出的最大元素数（16KB/Buffer）

class KernelGcd {
public:
    __aicore__ inline KernelGcd() {}
    // 初始化函数，完成内存初始化相关操作
    __aicore__ inline void Init(GM_ADDR self, GM_ADDR other, GM_ADDR out,
        uint32_t rowNum, uint32_t rowsPerCore,
        uint32_t outDim1, uint32_t outDim2, uint32_t outDim3,
        uint32_t ss0, uint32_t ss1, uint32_t ss2, uint32_t ss3,
        uint32_t os0, uint32_t os1, uint32_t os2, uint32_t os3)
    {
        this->rowNum = rowNum;
        this->outDim1 = outDim1;
        this->outDim2 = outDim2;
        this->outDim3 = outDim3;
        this->selfStride0 = ss0;
        this->selfStride1 = ss1;
        this->selfStride2 = ss2;
        this->selfStride3 = ss3;
        this->otherStride0 = os0;
        this->otherStride1 = os1;
        this->otherStride2 = os2;
        this->otherStride3 = os3;

        // 当前核负责的行区间 [rowStart, rowStart + rowCount)，超出部分裁剪为 0
        uint32_t blockIdx = AscendC::GetBlockIdx();
        this->rowStart = blockIdx * rowsPerCore;
        if (this->rowStart >= this->rowNum) {
            this->rowCount = 0;
        } else {
            uint32_t left = this->rowNum - this->rowStart;
            this->rowCount = left < rowsPerCore ? left : rowsPerCore;
        }
        // 核内 tile 长度：不超过最内维长度
        this->tileLength = this->outDim3 < MAX_TILE_LENGTH ? this->outDim3 : MAX_TILE_LENGTH;

        // 设置输入输出 Global Memory 起始地址（长度按输出上界，广播输入实际更小）
        this->selfGm.SetGlobalBuffer((__gm__ half *)self, this->rowNum * this->outDim3);
        this->otherGm.SetGlobalBuffer((__gm__ half *)other, this->rowNum * this->outDim3);
        this->outGm.SetGlobalBuffer((__gm__ half *)out, this->rowNum * this->outDim3);
        // 广播行整行取同一值时，需要直接读取 Global Memory 上的标量
        this->selfPtr = (__gm__ half *)self;
        this->otherPtr = (__gm__ half *)other;

        // pipe 内存管理对象为输入输出 Queue 分配内存，单位为字节
        pipe.InitBuffer(inQueueX, BUFFER_NUM, this->tileLength * sizeof(half));
        pipe.InitBuffer(inQueueY, BUFFER_NUM, this->tileLength * sizeof(half));
        pipe.InitBuffer(outQueueZ, BUFFER_NUM, this->tileLength * sizeof(half));
    }

    // 核心处理函数，实现算子逻辑，调用 CopyIn、Compute、CopyOut 完成三级流水操作
    __aicore__ inline void Process()
    {
        if (this->rowCount == 0 || this->tileLength == 0) {
            return;  // 本核无有效数据
        }
        for (uint32_t r = 0; r < this->rowCount; r++) {
            uint32_t row = this->rowStart + r;
            // 行号 -> 输出坐标 (i4, i3, i2)，行内 i1 从 0 到 outDim3
            uint32_t n12 = this->outDim1 * this->outDim2;
            uint32_t i4 = row / n12;
            uint32_t rem = row % n12;
            uint32_t i3 = rem / this->outDim2;
            uint32_t i2 = rem % this->outDim2;
            // 该行两个输入的基地址（元素数），行内偏移由 stride3 决定
            uint64_t selfRowBase = static_cast<uint64_t>(i4) * this->selfStride0 +
                static_cast<uint64_t>(i3) * this->selfStride1 + static_cast<uint64_t>(i2) * this->selfStride2;
            uint64_t otherRowBase = static_cast<uint64_t>(i4) * this->otherStride0 +
                static_cast<uint64_t>(i3) * this->otherStride1 + static_cast<uint64_t>(i2) * this->otherStride2;
            for (uint32_t t = 0; t < this->outDim3; t += this->tileLength) {
                uint32_t count = this->outDim3 - t < this->tileLength ? (this->outDim3 - t) : this->tileLength;
                CopyIn(selfRowBase + t, otherRowBase + t, count);
                Compute(count);
                CopyOut(static_cast<uint64_t>(row) * this->outDim3 + t, count);
            }
        }
    }

private:
    // 搬入函数：从 Global Memory 搬运一个 tile 至 Local Memory
    __aicore__ inline void CopyIn(uint64_t selfElemOfs, uint64_t otherElemOfs, uint32_t count)
    {
        AscendC::LocalTensor<half> xLocal = inQueueX.AllocTensor<half>();
        AscendC::LocalTensor<half> yLocal = inQueueY.AllocTensor<half>();
        CopyBlock(xLocal, this->selfGm, this->selfPtr, this->selfStride3, selfElemOfs, count);
        CopyBlock(yLocal, this->otherGm, this->otherPtr, this->otherStride3, otherElemOfs, count);
        inQueueX.EnQue(xLocal);
        inQueueY.EnQue(yLocal);
    }

    // 行内数据获取：stride3 为 1 时连续搬运；为 0 时整行为同一广播值，读标量后填充
    __aicore__ inline void CopyBlock(AscendC::LocalTensor<half> &dst, AscendC::GlobalTensor<half> &srcGm,
        __gm__ half *srcRaw, uint32_t stride3, uint64_t elemOfs, uint32_t count)
    {
        if (stride3 != 0) {
            AscendC::DataCopy(dst, srcGm[elemOfs], count);
        } else {
            half v = srcRaw[elemOfs];  // 广播标量直接从 Global Memory 读取
            for (uint32_t i = 0; i < count; i++) {
                dst.SetValue(i, v);
            }
        }
    }

    // 计算函数：逐元素欧几里得算法求最大公约数
    __aicore__ inline void Compute(uint32_t count)
    {
        AscendC::LocalTensor<half> xLocal = inQueueX.DeQue<half>();
        AscendC::LocalTensor<half> yLocal = inQueueY.DeQue<half>();
        AscendC::LocalTensor<half> zLocal = outQueueZ.AllocTensor<half>();
        for (uint32_t i = 0; i < count; i++) {
            // float16 转整型参与运算（测试用例取值均为可精确表示的整数）
            int32_t a = static_cast<int32_t>(static_cast<float>(xLocal.GetValue(i)));
            int32_t b = static_cast<int32_t>(static_cast<float>(yLocal.GetValue(i)));
            zLocal.SetValue(i, static_cast<half>(EuclidGcd(a, b)));
        }
        outQueueZ.EnQue<half>(zLocal);
        inQueueX.FreeTensor(xLocal);
        inQueueY.FreeTensor(yLocal);
    }

    // 欧几里得算法：gcd(a, b) = gcd(b, a mod b)，约定 gcd(0, 0) = 0
    static __aicore__ inline int32_t EuclidGcd(int32_t a, int32_t b)
    {
        if (a < 0) {
            a = -a;
        }
        if (b < 0) {
            b = -b;
        }
        while (b != 0) {
            int32_t c = a % b;
            a = b;
            b = c;
        }
        return a;
    }

    // 搬出函数：将计算结果从 Local Memory 搬运到 Global Memory（输出行内连续）
    __aicore__ inline void CopyOut(uint64_t outElemOfs, uint32_t count)
    {
        AscendC::LocalTensor<half> zLocal = outQueueZ.DeQue<half>();
        AscendC::DataCopy(this->outGm[outElemOfs], zLocal, count);
        outQueueZ.FreeTensor(zLocal);
    }

private:
    AscendC::TPipe pipe;  // TPipe 内存管理对象
    // 输入数据 Queue 队列管理对象，TPosition 为 VECIN
    AscendC::TQue<AscendC::QuePosition::VECIN, BUFFER_NUM> inQueueX, inQueueY;
    // 输出数据 Queue 队列管理对象，TPosition 为 VECOUT
    AscendC::TQue<AscendC::QuePosition::VECOUT, BUFFER_NUM> outQueueZ;
    // 管理输入输出 Global Memory 内存地址的对象
    AscendC::GlobalTensor<half> selfGm;
    AscendC::GlobalTensor<half> otherGm;
    AscendC::GlobalTensor<half> outGm;
    __gm__ half *selfPtr;   // 广播标量的直接读取地址
    __gm__ half *otherPtr;
    // Tiling 参数
    uint32_t rowNum;        // 输出总行数
    uint32_t outDim1;       // 输出 shape 各维
    uint32_t outDim2;
    uint32_t outDim3;
    uint32_t selfStride0;   // self 广播步长（元素数）
    uint32_t selfStride1;
    uint32_t selfStride2;
    uint32_t selfStride3;
    uint32_t otherStride0;  // other 广播步长（元素数）
    uint32_t otherStride1;
    uint32_t otherStride2;
    uint32_t otherStride3;
    // 核内状态
    uint32_t rowStart;      // 本核起始行号
    uint32_t rowCount;      // 本核处理行数
    uint32_t tileLength;    // 核内 tile 长度
};

// 核函数入口：gcd123
extern "C" __global__ __aicore__ void gcd123(GM_ADDR self, GM_ADDR other, GM_ADDR out,
    GM_ADDR workspace, GM_ADDR tiling)
{
    // 获取 Host 侧传入的 Tiling 参数
    GET_TILING_DATA(tilingData, tiling);
    KernelGcd op;
    op.Init(self, other, out,
        tilingData.rowNum, tilingData.rowsPerCore,
        tilingData.outDim1, tilingData.outDim2, tilingData.outDim3,
        tilingData.selfStride0, tilingData.selfStride1, tilingData.selfStride2, tilingData.selfStride3,
        tilingData.otherStride0, tilingData.otherStride1, tilingData.otherStride2, tilingData.otherStride3);
    op.Process();
}

#ifndef ASCENDC_CPU_DEBUG
// call of kernel function
void gcd123_do(uint32_t blockDim, void *l2ctrl, void *stream, uint8_t *self, uint8_t *other, uint8_t *out,
    uint8_t *workspace, uint8_t *tiling)
{
    gcd123<<<blockDim, l2ctrl, stream>>>(self, other, out, workspace, tiling);
}
#endif
