/**
 * @file relu.cpp
 * @brief Relu 算子 Kernel 侧实现(AscendC 框架)
 *
 * 算子规格:1 输入 1 输出,4 维 shape [N4, N3, N2, N1],数据类型 float16,Format = ND。
 *
 * 实现思路:
 *  - ND 格式数据连续存储,4 维张量按一维连续区间处理;
 *  - 多核并行:每个 AI Core 处理 totalLength / blockDim 个元素,最后一个核收尾;
 *  - UB 双缓冲:GlobalMemory -> UB -> 计算 -> UB -> GlobalMemory 三级流水;
 *  - 分块大小受 UB 容量约束(MAX_TILE),支持任意 shape 与尾块处理。
 */
#include "kernel_operator.h"
#include "../op_host/relu_tiling.h"

using namespace AscendC;

constexpr uint32_t BUFFER_NUM = 2;   // 队列深度:双缓冲
constexpr uint32_t MAX_TILE = 2048;  // 单次搬入 UB 的最大元素个数(float16 为 2B/elem,
                                     // 4 个缓冲合计约 16KB,远小于 910A/910B 的 UB 容量)

class KernelRelu {
public:
    __aicore__ inline KernelRelu() {}

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, uint32_t totalLength)
    {
        ASSERT(GetBlockNum() != 0 && "block dim can not be zero!");

        uint32_t blockNum = GetBlockNum();
        // 每个核平均分配的元素个数;除不尽的余数交给最后一个核处理
        this->blockLength = totalLength / blockNum;
        this->blockOffset = this->blockLength * GetBlockIdx();
        if (GetBlockIdx() == blockNum - 1) {
            this->blockLength += totalLength % blockNum;
        }

        // 按 UB 容量约束计算分块:实际循环次数与每块元素个数(最后一个分块可能不足)
        this->loopCount = (this->blockLength + MAX_TILE - 1) / MAX_TILE;
        this->tileLength = this->blockLength == 0
                               ? 1
                               : (this->blockLength + this->loopCount - 1) / this->loopCount;

        // 绑定本核负责的 GlobalMemory 输入/输出区间
        xGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(x) + this->blockOffset, this->blockLength);
        yGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(y) + this->blockOffset, this->blockLength);

        // 在 UB 上申请搬运队列(输入/输出各双缓冲)
        pipe.InitBuffer(inQueueX, BUFFER_NUM, this->tileLength * sizeof(half));
        pipe.InitBuffer(outQueueY, BUFFER_NUM, this->tileLength * sizeof(half));
    }

    __aicore__ inline void Process()
    {
        for (uint32_t i = 0; i < this->loopCount; i++) {
            CopyIn(i);
            Compute(i);
            CopyOut(i);
        }
    }

private:
    // 搬入:GlobalMemory -> UB
    __aicore__ inline void CopyIn(uint32_t progress)
    {
        LocalTensor<half> xLocal = inQueueX.AllocTensor<half>();
        DataCopy(xLocal, xGm[progress * this->tileLength], GetTileLength(progress));
        inQueueX.EnQue(xLocal);
    }

    // 计算:y = max(x, 0)
    __aicore__ inline void Compute(uint32_t progress)
    {
        LocalTensor<half> xLocal = inQueueX.DeQue<half>();
        LocalTensor<half> yLocal = outQueueY.AllocTensor<half>();
        Relu(yLocal, xLocal, GetTileLength(progress));
        outQueueY.EnQue(yLocal);
        inQueueX.FreeTensor(xLocal);
    }

    // 搬出:UB -> GlobalMemory
    __aicore__ inline void CopyOut(uint32_t progress)
    {
        LocalTensor<half> yLocal = outQueueY.DeQue<half>();
        DataCopy(yGm[progress * this->tileLength], yLocal, GetTileLength(progress));
        outQueueY.FreeTensor(yLocal);
    }

    // 当前分块的实际元素个数:最后一个分块可能不足 tileLength
    __aicore__ inline uint32_t GetTileLength(uint32_t progress)
    {
        uint32_t offset = progress * this->tileLength;
        uint32_t length = this->tileLength;
        if (offset + length > this->blockLength) {
            length = this->blockLength - offset;
        }
        return length;
    }

private:
    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> inQueueX;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outQueueY;
    GlobalTensor<half> xGm;
    GlobalTensor<half> yGm;
    uint32_t blockLength;   // 本核处理的元素个数(含尾块)
    uint32_t blockOffset;   // 本核数据区间的起始偏移
    uint32_t tileLength;    // 每个分块的元素个数
    uint32_t loopCount;     // 分块循环次数
};

/**
 * Kernel 入口函数:
 *  - 函数名即算子类型名,Host 侧通过 KernelLaunch 接口按此函数名调用;
 *  - 签名固定为 (GM_ADDR x, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling);
 *  - tiling 缓冲区中为 Host 侧 TilingFunc 写入的 ReluTilingData。
 */
extern "C" __global__ __aicore__ void relu(GM_ADDR x, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)
{
    GET_TILING_DATA(tilingData, tiling);
    KernelRelu op;
    op.Init(x, y, tilingData.totalLength);
    op.Process();
}
