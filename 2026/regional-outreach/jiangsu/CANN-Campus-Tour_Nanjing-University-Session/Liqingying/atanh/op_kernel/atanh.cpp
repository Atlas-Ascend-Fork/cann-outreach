/*
 * atanh 算子 Kernel 侧实现（AscendC，float16，ND 格式，4 维 Shape）
 * 将 [N4, N3, N2, N1] 视作长度为 totalLength 的一维数据进行分片计算。
 */
#include "kernel_operator.h"

#include "../op_host/atanh_tiling.h"

using namespace AscendC;

constexpr int BUFFER_NUM = 2;  // double buffer

class KernelAtanh {
public:
    __aicore__ inline KernelAtanh() {}
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, uint32_t totalLength,
                                uint32_t tileLength, uint32_t blockIdx,
                                uint32_t blockNum, uint32_t tailLength)
    {
        this->totalLength_ = totalLength;
        this->tileLength_ = tileLength;

        // 每个核处理的元素个数：前面 blockNum-tailLength 个核处理 perCore，多出的尾部均分给前 tailLength 个核
        uint32_t perCore = totalLength / blockNum;
        uint32_t offset = blockIdx * perCore;
        this->coreLength_ = perCore;
        if (blockIdx < tailLength) {
            this->coreLength_ = perCore + 1;
            offset = blockIdx * (perCore + 1);
        }

        xGm_.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(x + offset * sizeof(half)), coreLength_);
        yGm_.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(y + offset * sizeof(half)), coreLength_);

        pipe_.InitBuffer(inQueueX_, BUFFER_NUM, tileLength_ * sizeof(half));
        pipe_.InitBuffer(outQueueY_, BUFFER_NUM, tileLength_ * sizeof(half));
    }

    __aicore__ inline void Process()
    {
        int32_t loopCount = coreLength_ / tileLength_;
        uint32_t tail = coreLength_ % tileLength_;
        for (int32_t i = 0; i < loopCount; ++i) {
            CopyIn(i * tileLength_, tileLength_);
            Compute(tileLength_);
            CopyOut(i * tileLength_, tileLength_);
        }
        if (tail > 0) {
            CopyIn(loopCount * tileLength_, tail);
            Compute(tail);
            CopyOut(loopCount * tileLength_, tail);
        }
    }

private:
    __aicore__ inline void CopyIn(uint32_t offset, uint32_t length)
    {
        LocalTensor<half> xLocal = inQueue_.AllocTensor<half>();
        DataCopy(xLocal, xGm_[offset], length * sizeof(half));
        inQueue_.EnQue(xLocal);
    }

    __aicore__ inline void Compute(uint32_t length)
    {
        LocalTensor<half> xLocal = inQueue_.DeQue<half>();
        LocalTensor<half> yLocal = outQueue_.AllocTensor<half>();

        // 高阶 API：y = atanh(x)
        Atanh<half>(yLocal, xLocal, length);

        outQueue_.EnQue<half>(yLocal);
        inQueue_.FreeTensor(xLocal);
    }

    __aicore__ inline void CopyOut(uint32_t offset, uint32_t length)
    {
        LocalTensor<half> yLocal = outQueue_.DeQue<half>();
        DataCopy(yGm_[offset], yLocal, length * sizeof(half));
        outQueue_.FreeTensor(yLocal);
    }

private:
    TPipe pipe_;
    TQue<QuePosition::VECIN, BUFFER_NUM> inQueueX_;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outQueueY_;
    GlobalTensor<half> xGm_;
    GlobalTensor<half> yGm_;

    uint32_t totalLength_ = 0;
    uint32_t tileLength_ = 0;
    uint32_t coreLength_ = 0;
};

extern "C" __global__ __aicore__ void atanh(GM_ADDR x, GM_ADDR y, GM_ADDR tiling)
{
    GET_TILING_DATA(tilingData, tiling);
    KernelAtanh op;
    op.Init(x, y, tilingData.totalLength, tilingData.tileLength,
            GetBlockIdx(), tilingData.blockNum, tilingData.tailLength);
    op.Process();
}
