/**
 * @file atanh.cpp
 * @brief AscendC 自定义算子 atanh 的 Kernel 侧实现。
 *
 * 计算 y = atanh(x) = 0.5 * ln((1 + x) / (1 - x))，逐元素计算。
 * 输入/输出：float16，Shape [N4, N3, N2, N1]，格式 ND。
 * 采用 TPipe + TQue 双缓冲（CopyIn -> Compute -> CopyOut）流水线。
 */
#include "kernel_operator.h"

#include "atanh_tiling.h"

using namespace AscendC;

constexpr int32_t BUFFER_NUM = 2;  // 每个队列的缓冲个数（双缓冲）
constexpr int32_t ALIGN_NUM = 16;  // float16 下 32B 对齐所需的元素个数

class KernelAtanh {
public:
    __aicore__ inline KernelAtanh() {}

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, uint64_t totalLength, uint32_t tileNum)
    {
        uint32_t blockIdx = GetBlockIdx();
        uint32_t blockNum = GetBlockNum();

        // 多核切分：每核处理 base 个元素，余数由最后一个核承担
        uint64_t base = totalLength / blockNum;
        uint64_t extra = totalLength % blockNum;
        this->coreOffset = blockIdx * base;
        this->coreLength = base + ((blockIdx == blockNum - 1) ? extra : 0);

        this->tileNum = tileNum;
        this->loopCount = tileNum * BUFFER_NUM;
        if (this->coreLength > 0 && this->loopCount > 0) {
            // 向上取整，并对齐到 32B（16 个 float16 元素）
            this->tileLength = (this->coreLength + this->loopCount - 1) / this->loopCount;
            this->tileLength = (this->tileLength + ALIGN_NUM - 1) / ALIGN_NUM * ALIGN_NUM;
            this->tileLength = (this->tileLength > 0) ? this->tileLength : ALIGN_NUM;
            this->actualLoop =
                (this->coreLength + this->tileLength - 1) / this->tileLength;  // 实际循环次数
            this->lastTileLength = this->coreLength - (this->actualLoop - 1) * this->tileLength;
        }

        xGm.SetGlobalBuffer((__gm__ half *)x, totalLength);
        yGm.SetGlobalBuffer((__gm__ half *)y, totalLength);

        pipe.InitBuffer(inQueueX, BUFFER_NUM, this->tileLength * sizeof(half));
        pipe.InitBuffer(outQueueY, BUFFER_NUM, this->tileLength * sizeof(half));
    }

    __aicore__ inline void Process()
    {
        if (this->coreLength == 0 || this->tileLength == 0) {
            return;
        }
        for (int32_t i = 0; i < this->actualLoop; i++) {
            CopyIn(i);
            Compute(i);
            CopyOut(i);
        }
    }

private:
    __aicore__ inline uint32_t GetCopyCount(int32_t progress)
    {
        // 搬运个数向上对齐到 32B，末尾在分配的缓冲范围内补齐
        uint32_t count = (progress == this->actualLoop - 1) ? this->lastTileLength : this->tileLength;
        return (count + ALIGN_NUM - 1) / ALIGN_NUM * ALIGN_NUM;
    }

    __aicore__ inline void CopyIn(int32_t progress)
    {
        LocalTensor<half> xLocal = inQueueX.AllocTensor<half>();
        DataCopy(xLocal, xGm[this->coreOffset + progress * this->tileLength], GetCopyCount(progress));
        inQueueX.EnQue(xLocal);
    }

    __aicore__ inline void Compute(int32_t progress)
    {
        LocalTensor<half> xLocal = inQueueX.DeQue<half>();
        LocalTensor<half> yLocal = outQueueY.AllocTensor<half>();

        // 实际参与计算的元素个数（不含对齐补齐部分）
        uint32_t count = (progress == this->actualLoop - 1) ? this->lastTileLength : this->tileLength;
        AscendC::Atanh(yLocal, xLocal, count);

        outQueueY.EnQue<half>(yLocal);
        inQueueX.FreeTensor(xLocal);
    }

    __aicore__ inline void CopyOut(int32_t progress)
    {
        LocalTensor<half> yLocal = outQueueY.DeQue<half>();
        DataCopy(yGm[this->coreOffset + progress * this->tileLength], yLocal, GetCopyCount(progress));
        outQueueY.FreeTensor(yLocal);
    }

private:
    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> inQueueX;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outQueueY;
    GlobalTensor<half> xGm;
    GlobalTensor<half> yGm;

    uint64_t coreOffset = 0;    // 本核在全局数据中的起始偏移
    uint64_t coreLength = 0;    // 本核处理的元素个数
    uint32_t tileNum = 1;       // 每核数据分块个数（Host 下发）
    uint32_t loopCount = 1;     // tileNum * BUFFER_NUM
    uint32_t actualLoop = 0;    // 实际循环次数
    uint32_t tileLength = 0;    // 每块元素个数（32B 对齐）
    uint32_t lastTileLength =0; // 末块实际元素个数
};

extern "C" __global__ __aicore__ void atanh(GM_ADDR x, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(AtanhTilingData);
    GET_TILING_DATA(tilingData, tiling);
    KernelAtanh op;
    op.Init(x, y, tilingData.totalLength, tilingData.tileNum);
    op.Process();
}
