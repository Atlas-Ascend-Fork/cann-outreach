#include <cstdint>

#include "add_custom_tiling.h"
#include "kernel_operator.h"

using namespace AscendC;

namespace {

constexpr uint32_t kBufferNum = 2U;
constexpr uint32_t kFloat16ElementsPerBlock = 32U / sizeof(uint16_t);

class KernelAddCustom {
public:
    __aicore__ inline KernelAddCustom() = default;

    __aicore__ inline void Init(
        GM_ADDR x,
        GM_ADDR y,
        GM_ADDR z,
        const AddCustomTilingData& tilingData)
    {
        totalLength_ = tilingData.totalLength;
        blockLength_ = tilingData.blockLength;
        tileLength_ = tilingData.tileLength;

        const uint64_t blockStart =
            static_cast<uint64_t>(GetBlockIdx()) * static_cast<uint64_t>(blockLength_);
        if (blockStart < totalLength_) {
            const uint64_t remain = static_cast<uint64_t>(totalLength_) - blockStart;
            currentBlockLength_ = static_cast<uint32_t>(
                remain < static_cast<uint64_t>(blockLength_) ? remain : blockLength_);
        } else {
            currentBlockLength_ = 0U;
        }

        xGm_.SetGlobalBuffer(
            reinterpret_cast<__gm__ half*>(x) + blockStart, currentBlockLength_);
        yGm_.SetGlobalBuffer(
            reinterpret_cast<__gm__ half*>(y) + blockStart, currentBlockLength_);
        zGm_.SetGlobalBuffer(
            reinterpret_cast<__gm__ half*>(z) + blockStart, currentBlockLength_);

        pipe_.InitBuffer(inQueueX_, kBufferNum, tileLength_ * sizeof(half));
        pipe_.InitBuffer(inQueueY_, kBufferNum, tileLength_ * sizeof(half));
        pipe_.InitBuffer(outQueueZ_, kBufferNum, tileLength_ * sizeof(half));
    }

    __aicore__ inline void Process()
    {
        if (currentBlockLength_ == 0U) {
            return;
        }

        const uint32_t loopCount =
            currentBlockLength_ / tileLength_ +
            static_cast<uint32_t>(currentBlockLength_ % tileLength_ != 0U);
        for (uint32_t index = 0U; index < loopCount; ++index) {
            const uint32_t offset = index * tileLength_;
            const uint32_t remaining = currentBlockLength_ - offset;
            const uint32_t processLength =
                remaining < tileLength_ ? remaining : tileLength_;

            CopyIn(offset, processLength);
            Compute(processLength);
            CopyOut(offset, processLength);
        }
    }

private:
    __aicore__ inline void CopyIn(uint32_t offset, uint32_t length)
    {
        LocalTensor<half> xLocal = inQueueX_.AllocTensor<half>();
        LocalTensor<half> yLocal = inQueueY_.AllocTensor<half>();

        const uint32_t byteLength = length * static_cast<uint32_t>(sizeof(half));
        const DataCopyExtParams copyParams{1U, byteLength, 0U, 0U, 0U};
        const DataCopyPadExtParams<half> padParams{true, 0U, 0U, 0};

        DataCopyPad(xLocal, xGm_[offset], copyParams, padParams);
        DataCopyPad(yLocal, yGm_[offset], copyParams, padParams);

        inQueueX_.EnQue(xLocal);
        inQueueY_.EnQue(yLocal);
    }

    __aicore__ inline void Compute(uint32_t length)
    {
        LocalTensor<half> xLocal = inQueueX_.DeQue<half>();
        LocalTensor<half> yLocal = inQueueY_.DeQue<half>();
        LocalTensor<half> zLocal = outQueueZ_.AllocTensor<half>();

        // Vector instructions operate on 32-byte blocks. The final block may
        // contain padding, but CopyOut emits only the valid byte range.
        const uint32_t computeLength =
            (length + kFloat16ElementsPerBlock - 1U) /
            kFloat16ElementsPerBlock * kFloat16ElementsPerBlock;
        Add(zLocal, xLocal, yLocal, computeLength);

        outQueueZ_.EnQue(zLocal);
        inQueueX_.FreeTensor(xLocal);
        inQueueY_.FreeTensor(yLocal);
    }

    __aicore__ inline void CopyOut(uint32_t offset, uint32_t length)
    {
        LocalTensor<half> zLocal = outQueueZ_.DeQue<half>();
        const DataCopyExtParams copyParams{
            1U,
            length * static_cast<uint32_t>(sizeof(half)),
            0U,
            0U,
            0U
        };
        DataCopyPad(zGm_[offset], zLocal, copyParams);
        outQueueZ_.FreeTensor(zLocal);
    }

private:
    TPipe pipe_;
    TQue<TPosition::VECIN, kBufferNum> inQueueX_;
    TQue<TPosition::VECIN, kBufferNum> inQueueY_;
    TQue<TPosition::VECOUT, kBufferNum> outQueueZ_;
    GlobalTensor<half> xGm_;
    GlobalTensor<half> yGm_;
    GlobalTensor<half> zGm_;
    uint32_t totalLength_ = 0U;
    uint32_t blockLength_ = 0U;
    uint32_t tileLength_ = 0U;
    uint32_t currentBlockLength_ = 0U;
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
    GET_TILING_DATA(tilingData, tiling);

    KernelAddCustom op;
    op.Init(x, y, z, tilingData);
    op.Process();
}
