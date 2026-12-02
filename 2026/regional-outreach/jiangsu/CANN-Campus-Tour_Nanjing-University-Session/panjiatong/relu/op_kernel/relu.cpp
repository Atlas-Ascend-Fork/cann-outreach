/**
 * \file relu.cpp
 * \brief Relu 算子核函数（Kernel）侧实现：y = max(0, x)
 *
 * - 输入 x / 输出 y 均为 float16，ND 格式，4 维 shape [N4, N3, N2, N1]（其他维数同样适用）
 * - 多核切分：Tiling 侧配置 NUM_BLOCKS 个 AICore，每个核用 GetBlockIdx() 取一段连续数据，
 *   不能整除时余数并入最后一个核
 * - 单核内以 TILE_SIZE 个元素为单位做双缓冲流水线（CopyIn -> Compute -> CopyOut）
 * - 对齐说明：DataCopy 要求 count * sizeof(half) 为 32 字节对齐（即元素数为 16 的倍数），
 *   不满足的尾段改用 DataCopyPad（搬入时右侧填充至 32B，搬出时自动丢弃填充数据）
 */

#include "kernel_operator.h"
#include "relu_tiling.h"

using namespace AscendC;

constexpr uint32_t TILE_SIZE = 512; // 单次搬运/计算块大小（元素数），必须是 16 的倍数，512 * 2B = 1KB
constexpr int32_t BUFFER_NUM = 2;   // 双缓冲队列深度

class KernelRelu {
public:
    __aicore__ inline KernelRelu() {}

    __aicore__ inline void Init(__gm__ uint8_t* x, __gm__ uint8_t* y, uint32_t totalLength)
    {
        this->coreNum = GetBlockNum(); // 实际启动的核数（= Tiling 侧设置的 NUM_BLOCKS）
        this->coreId = GetBlockIdx();  // 当前核编号
        // 每核处理长度：总量均分，余数并入最后一个核
        this->perCoreLen = (totalLength + this->coreNum - 1) / this->coreNum;
        this->start = this->coreId * this->perCoreLen;
        if (this->start >= totalLength) {
            this->coreLen = 0;
        } else if (this->perCoreLen > totalLength - this->start) {
            this->coreLen = totalLength - this->start;
        } else {
            this->coreLen = this->perCoreLen;
        }
        this->loopCount = (this->coreLen + TILE_SIZE - 1) / TILE_SIZE;

        // 设置本核 GM 起始地址（多核切分的关键）
        xGm.SetGlobalBuffer((__gm__ half*)x + this->start, this->coreLen);
        yGm.SetGlobalBuffer((__gm__ half*)y + this->start, this->coreLen);

        // 为队列分配 UB 内存，单位为字节
        pipe.InitBuffer(inQueueX, BUFFER_NUM, TILE_SIZE * sizeof(half));
        pipe.InitBuffer(outQueueY, BUFFER_NUM, TILE_SIZE * sizeof(half));
    }

    __aicore__ inline void Process()
    {
        if (this->coreLen == 0) {
            return;
        }
        for (int32_t i = 0; i < this->loopCount; i++) {
            CopyIn(i);
            Compute(i);
            CopyOut(i);
        }
    }

private:
    // 第 progress 块的实际元素数（最后一块可能小于 TILE_SIZE）
    __aicore__ inline uint32_t ChunkLen(int32_t progress)
    {
        uint32_t remain = this->coreLen - static_cast<uint32_t>(progress) * TILE_SIZE;
        return remain >= TILE_SIZE ? TILE_SIZE : remain;
    }

    __aicore__ inline void CopyIn(int32_t progress)
    {
        LocalTensor<half> xLocal = inQueueX.AllocTensor<half>();
        uint32_t chunk = ChunkLen(progress);
        if (chunk % 16 == 0) {
            // 32 字节对齐：直接使用 DataCopy
            DataCopy(xLocal, xGm[progress * TILE_SIZE], chunk);
        } else {
            // 尾段非 32B 对齐：DataCopyPad 右侧填充至 32B
            DataCopyExtParams copyParams{1, chunk * sizeof(half), 0, 0, 0};
            DataCopyPadExtParams<half> padParams{true, 0, static_cast<uint8_t>(16 - chunk % 16), 0};
            DataCopyPad(xLocal, xGm[progress * TILE_SIZE], copyParams, padParams);
        }
        inQueueX.EnQue(xLocal);
    }

    __aicore__ inline void Compute(int32_t progress)
    {
        LocalTensor<half> xLocal = inQueueX.DeQue<half>();
        LocalTensor<half> yLocal = outQueueY.AllocTensor<half>();
        // Relu：y = max(0, x)
        // 若当前 CANN 版本无 AscendC::Relu 接口，可改用：
        // AscendC::Maxs(yLocal, xLocal, static_cast<half>(0), ChunkLen(progress));
        Relu(yLocal, xLocal, ChunkLen(progress));
        outQueueY.EnQue(yLocal);
        inQueueX.FreeTensor(xLocal);
    }

    __aicore__ inline void CopyOut(int32_t progress)
    {
        LocalTensor<half> yLocal = outQueueY.DeQue<half>();
        uint32_t chunk = ChunkLen(progress);
        if (chunk % 16 == 0) {
            DataCopy(yGm[progress * TILE_SIZE], yLocal, chunk);
        } else {
            // 非对齐尾段：搬出时自动丢弃填充数据
            DataCopyExtParams copyParams{1, chunk * sizeof(half), 0, 0, 0};
            DataCopyPad(yGm[progress * TILE_SIZE], yLocal, copyParams);
        }
        outQueueY.FreeTensor(yLocal);
    }

private:
    TPipe pipe;
    TQue<TPosition::VECIN, BUFFER_NUM> inQueueX;
    TQue<TPosition::VECOUT, BUFFER_NUM> outQueueY;
    GlobalTensor<half> xGm;
    GlobalTensor<half> yGm;
    uint32_t coreNum;
    uint32_t coreId;
    uint32_t perCoreLen;
    uint32_t start;
    uint32_t coreLen;
    uint32_t loopCount;
};

extern "C" __global__ __aicore__ void relu(__gm__ uint8_t* x, __gm__ uint8_t* y, __gm__ uint8_t* workspace,
                                           __gm__ uint8_t* tiling)
{
    AscendC::InitSocState();

    REGISTER_TILING_DEFAULT(ReluTilingData); // 注册 TilingData 结构体类型
    GET_TILING_DATA(tilingData, tiling);     // 反序列化 tiling 参数为结构体实例

    KernelRelu op;
    op.Init(x, y, tilingData.totalLength);
    op.Process();

    AscendC::PipeBarrier<PIPE_ALL>();
}
