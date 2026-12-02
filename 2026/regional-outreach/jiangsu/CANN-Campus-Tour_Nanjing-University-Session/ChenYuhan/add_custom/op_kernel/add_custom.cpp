#include "kernel_operator.h"

#include "add_custom_tiling.h"

using namespace AscendC;

class KernelAdd {
public:
    __aicore__ KernelAdd() {}
    __aicore__ ~KernelAdd() {}

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, GM_ADDR z, const AddCustomTilingData *__restrict tiling)
    {
        ASSERT(tiling != nullptr);
        totalLength_ = tiling->totalLength;
        tileNum_ = tiling->tileNum;

        blockIdx_ = GetBlockIdx();
        // 多核均分，余量依次分给前面的core
        uint32_t avgLength = totalLength_ / USE_CORE_NUM;
        uint32_t remainLength = totalLength_ % USE_CORE_NUM;
        blockLength_ = (blockIdx_ < remainLength) ? avgLength + 1 : avgLength;
        blockOffset_ = blockIdx_ * avgLength + (blockIdx_ < remainLength ? blockIdx_ : remainLength);

        if (blockLength_ == 0) {
            tileNum_ = 0;
            return;
        }
        tileLength_ = blockLength_ / tileNum_;
        tailLength_ = blockLength_ % tileNum_;

        xGm.SetGlobalBuffer((__gm__ half *)x + blockOffset_, blockLength_);
        yGm.SetGlobalBuffer((__gm__ half *)y + blockOffset_, blockLength_);
        zGm.SetGlobalBuffer((__gm__ half *)z + blockOffset_, blockLength_);

        // 缓冲区按单次搬运的最大长度申请，兼容尾部不整除的场景
        uint32_t bufLength = (tailLength_ > tileLength_) ? tailLength_ : tileLength_;
        pipe_.InitBuffer(inQueueX, BUFFER_NUM, bufLength * sizeof(half));
        pipe_.InitBuffer(inQueueY, BUFFER_NUM, bufLength * sizeof(half));
        pipe_.InitBuffer(outQueueZ, BUFFER_NUM, bufLength * sizeof(half));
    }

    __aicore__ inline void Process()
    {
        for (int32_t i = 0; i < tileNum_; i++) {
            CopyIn(i);
            Compute(i);
            CopyOut(i);
        }
        // 处理不整除的尾部数据
        if (tailLength_ > 0) {
            CopyInTail();
            ComputeTail();
            CopyOutTail();
        }
    }

private:
    __aicore__ inline void CopyIn(int32_t progress)
    {
        LocalTensor<half> xLocal = inQueueX.AllocTensor<half>();
        LocalTensor<half> yLocal = inQueueY.AllocTensor<half>();
        DataCopy(xLocal, xGm[progress * tileLength_], tileLength_ * sizeof(half));
        DataCopy(yLocal, yGm[progress * tileLength_], tileLength_ * sizeof(half));
        inQueueX.EnQue(xLocal);
        inQueueY.EnQue(yLocal);
    }

    __aicore__ inline void Compute(int32_t progress)
    {
        LocalTensor<half> xLocal = inQueueX.DeQue<half>();
        LocalTensor<half> yLocal = inQueueY.DeQue<half>();
        LocalTensor<half> zLocal = outQueueZ.AllocTensor<half>();

        Add(zLocal, xLocal, yLocal, tileLength_);  // z = x + y

        outQueueZ.EnQue<half>(zLocal);
        inQueueX.FreeTensor(xLocal);
        inQueueY.FreeTensor(yLocal);
    }

    __aicore__ inline void CopyOut(int32_t progress)
    {
        LocalTensor<half> zLocal = outQueueZ.DeQue<half>();
        DataCopy(zGm[progress * tileLength_], zLocal, tileLength_ * sizeof(half));
        outQueueZ.FreeTensor(zLocal);
    }

    __aicore__ inline void CopyInTail()
    {
        LocalTensor<half> xLocal = inQueueX.AllocTensor<half>();
        LocalTensor<half> yLocal = inQueueY.AllocTensor<half>();
        DataCopy(xLocal, xGm[tileNum_ * tileLength_], tailLength_ * sizeof(half));
        DataCopy(yLocal, yGm[tileNum_ * tileLength_], tailLength_ * sizeof(half));
        inQueueX.EnQue(xLocal);
        inQueueY.EnQue(yLocal);
    }

    __aicore__ inline void ComputeTail()
    {
        LocalTensor<half> xLocal = inQueueX.DeQue<half>();
        LocalTensor<half> yLocal = inQueueY.DeQue<half>();
        LocalTensor<half> zLocal = outQueueZ.AllocTensor<half>();

        Add(zLocal, xLocal, yLocal, tailLength_);

        outQueueZ.EnQue<half>(zLocal);
        inQueueX.FreeTensor(xLocal);
        inQueueY.FreeTensor(yLocal);
    }

    __aicore__ inline void CopyOutTail()
    {
        LocalTensor<half> zLocal = outQueueZ.DeQue<half>();
        DataCopy(zGm[tileNum_ * tileLength_], zLocal, tailLength_ * sizeof(half));
        outQueueZ.FreeTensor(zLocal);
    }

private:
    TPipe pipe_;
    TQue<QuePosition::VECIN, BUFFER_NUM> inQueueX;
    TQue<QuePosition::VECIN, BUFFER_NUM> inQueueY;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outQueueZ;
    GlobalTensor<half> xGm;
    GlobalTensor<half> yGm;
    GlobalTensor<half> zGm;

    uint32_t blockIdx_ = 0;
    uint32_t blockLength_ = 0;
    uint32_t blockOffset_ = 0;
    uint32_t totalLength_ = 0;
    uint32_t tileNum_ = 0;
    uint32_t tileLength_ = 0;
    uint32_t tailLength_ = 0;
};

extern "C" __global__ __aicore__ void add_custom(GM_ADDR x, GM_ADDR y, GM_ADDR z, GM_ADDR tiling)
{
    KernelAdd op;
    op.Init(x, y, z, reinterpret_cast<AddCustomTilingData *>(tiling));
    op.Process();
}
