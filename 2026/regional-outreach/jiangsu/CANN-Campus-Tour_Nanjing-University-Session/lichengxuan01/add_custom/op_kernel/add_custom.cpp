#include "kernel_operator.h"

#include "add_custom_tiling.h"

using namespace AscendC;

namespace {

constexpr int32_t BUFFER_NUM = 2;

class KernelAddCustom {
public:
    __aicore__ inline KernelAddCustom() {}

    __aicore__ inline void Init(
        GM_ADDR x,
        GM_ADDR y,
        GM_ADDR z,
        const AddCustomTilingData& tiling)
    {
        const uint32_t blockIdx = GetBlockIdx();
        const uint32_t start = blockIdx * tiling.blockFactor;
        if (start >= tiling.totalLength) {
            blockLength_ = 0U;
            return;
        }

        const uint32_t remaining = tiling.totalLength - start;
        blockLength_ =
            tiling.blockFactor < remaining ? tiling.blockFactor : remaining;
        tileLength_ =
            tiling.tileLength < blockLength_ ? tiling.tileLength : blockLength_;
        if (tileLength_ == 0U) {
            tileLength_ = 1U;
        }

        xGm_.SetGlobalBuffer(
            reinterpret_cast<__gm__ half*>(x) + start,
            blockLength_);
        yGm_.SetGlobalBuffer(
            reinterpret_cast<__gm__ half*>(y) + start,
            blockLength_);
        zGm_.SetGlobalBuffer(
            reinterpret_cast<__gm__ half*>(z) + start,
            blockLength_);

        pipe_.InitBuffer(
            inputQueueX_,
            BUFFER_NUM,
            tileLength_ * sizeof(half));
        pipe_.InitBuffer(
            inputQueueY_,
            BUFFER_NUM,
            tileLength_ * sizeof(half));
        pipe_.InitBuffer(
            outputQueueZ_,
            BUFFER_NUM,
            tileLength_ * sizeof(half));
    }

    __aicore__ inline void Process()
    {
        if (blockLength_ == 0U) {
            return;
        }
        const uint32_t loopCount =
            (blockLength_ + tileLength_ - 1U) / tileLength_;
        for (uint32_t tile = 0U; tile < loopCount; ++tile) {
            const uint32_t offset = tile * tileLength_;
            const uint32_t remaining = blockLength_ - offset;
            const uint32_t currentLength =
                tileLength_ < remaining ? tileLength_ : remaining;
            CopyIn(offset, currentLength);
            Compute(currentLength);
            CopyOut(offset, currentLength);
        }
    }

private:
    __aicore__ inline void CopyIn(
        uint32_t offset,
        uint32_t currentLength)
    {
        LocalTensor<half> xLocal = inputQueueX_.AllocTensor<half>();
        LocalTensor<half> yLocal = inputQueueY_.AllocTensor<half>();

        DataCopyParams copyParams{
            1,
            static_cast<uint16_t>(currentLength * sizeof(half)),
            0,
            0};
        DataCopyPad(
            xLocal,
            xGm_[offset],
            copyParams,
            {false, 0, 0, 0});
        DataCopyPad(
            yLocal,
            yGm_[offset],
            copyParams,
            {false, 0, 0, 0});
        inputQueueX_.EnQue(xLocal);
        inputQueueY_.EnQue(yLocal);
    }

    __aicore__ inline void Compute(uint32_t currentLength)
    {
        LocalTensor<half> xLocal = inputQueueX_.DeQue<half>();
        LocalTensor<half> yLocal = inputQueueY_.DeQue<half>();
        LocalTensor<half> zLocal = outputQueueZ_.AllocTensor<half>();
        Add(zLocal, xLocal, yLocal, currentLength);
        outputQueueZ_.EnQue(zLocal);
        inputQueueX_.FreeTensor(xLocal);
        inputQueueY_.FreeTensor(yLocal);
    }

    __aicore__ inline void CopyOut(
        uint32_t offset,
        uint32_t currentLength)
    {
        LocalTensor<half> zLocal = outputQueueZ_.DeQue<half>();
        DataCopyParams copyParams{
            1,
            static_cast<uint16_t>(currentLength * sizeof(half)),
            0,
            0};
        DataCopyPad(zGm_[offset], zLocal, copyParams);
        outputQueueZ_.FreeTensor(zLocal);
    }

    TPipe pipe_;
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueueX_;
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueueY_;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outputQueueZ_;
    GlobalTensor<half> xGm_;
    GlobalTensor<half> yGm_;
    GlobalTensor<half> zGm_;
    uint32_t blockLength_ = 0U;
    uint32_t tileLength_ = 0U;
};

}  // namespace

extern "C" __global__ __aicore__ void add_custom(
    GM_ADDR x,
    GM_ADDR y,
    GM_ADDR z,
    GM_ADDR workspace,
    GM_ADDR tiling)
{
    (void)workspace;
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    REGISTER_TILING_DEFAULT(AddCustomTilingData);
    GET_TILING_DATA(tilingData, tiling);

    KernelAddCustom op;
    op.Init(x, y, z, tilingData);
    op.Process();
}
