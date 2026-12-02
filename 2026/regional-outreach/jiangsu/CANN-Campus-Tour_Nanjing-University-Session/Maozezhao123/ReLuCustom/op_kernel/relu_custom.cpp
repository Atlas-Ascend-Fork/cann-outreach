#include "kernel_operator.h"
#include "relu_tiling.h"

using namespace AscendC;

constexpr int BUFFER_NUM = 2;  // double buffer

class KernelReLU {
public:
    __aicore__ inline KernelReLU() {}
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, uint32_t totalLength, uint32_t tileLength)
    {
        uint32_t blockIdx = GetBlockIdx();
        uint32_t blockNum = GetBlockNum();

        // 均匀拆分，余数依次分给前面的 core
        uint32_t perCore = totalLength / blockNum;
        uint32_t remainder = totalLength % blockNum;
        this->blockOffset_ = blockIdx * perCore + (blockIdx < remainder ? blockIdx : remainder);
        this->blockLength_ = perCore + (blockIdx < remainder ? 1 : 0);

        this->tileLength_ = tileLength;
        this->tileNum_ = this->blockLength_ == 0 ? 0 :
            (this->blockLength_ + tileLength_ - 1) / tileLength_;
        this->lastTileLength_ = this->blockLength_ == 0 ? 0 :
            (this->blockLength_ - (this->tileNum_ - 1) * tileLength_);

        xGm_.SetGlobalBuffer((__gm__ half*)x + this->blockOffset_, this->blockLength_);
        yGm_.SetGlobalBuffer((__gm__ half*)y + this->blockOffset_, this->blockLength_);

        pipe_.InitBuffer(inQueueX_, BUFFER_NUM, tileLength_ * sizeof(half));
        pipe_.InitBuffer(outQueueY_, BUFFER_NUM, tileLength_ * sizeof(half));
    }

    __aicore__ inline void Process()
    {
        if (blockLength_ == 0) {
            return;
        }
        for (int32_t i = 0; i < tileNum_; i++) {
            CopyIn(i);
            Compute(i);
            CopyOut(i);
        }
    }

private:
    __aicore__ inline uint32_t GetCurLength(int32_t progress)
    {
        return (progress == tileNum_ - 1) ? lastTileLength_ : tileLength_;
    }

    __aicore__ inline void CopyIn(int32_t progress)
    {
        LocalTensor<half> xLocal = inQueueX_.AllocTensor<half>();
        DataCopy(xLocal, xGm_[progress * tileLength_], GetCurLength(progress));
        inQueueX_.EnQue(xLocal);
    }

    __aicore__ inline void Compute(int32_t progress)
    {
        LocalTensor<half> xLocal = inQueueX_.DeQue<half>();
        LocalTensor<half> yLocal = outQueueY_.AllocTensor<half>();
        // ReLU: y = max(x, 0)
        half zero = (half)0;
        Maxs<half, half>(yLocal, xLocal, zero, GetCurLength(progress));
        outQueueY_.EnQue<half>(yLocal);
        inQueueX_.FreeTensor(xLocal);
    }

    __aicore__ inline void CopyOut(int32_t progress)
    {
        LocalTensor<half> yLocal = outQueueY_.DeQue<half>();
        DataCopy(yGm_[progress * tileLength_], yLocal, GetCurLength(progress));
        outQueueY_.FreeTensor(yLocal);
    }

private:
    TPipe pipe_;
    TQue<QuePosition::VECIN, BUFFER_NUM> inQueueX_;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outQueueY_;
    GlobalTensor<half> xGm_;
    GlobalTensor<half> yGm_;

    uint32_t blockLength_ = 0;
    uint32_t blockOffset_ = 0;
    uint32_t tileNum_ = 0;
    uint32_t tileLength_ = 0;
    uint32_t lastTileLength_ = 0;
};

extern "C" __global__ __aicore__ void relu_custom(GM_ADDR x, GM_ADDR y, GM_ADDR tilingGm)
{
    GET_TILING_DATA(tilingData, tilingGm);
    KernelReLU op;
    op.Init(x, y, tilingData.totalLength, tilingData.tileLength);
    op.Process();
}
