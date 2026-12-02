/**
 * @file add_custom.cpp
 * @brief Kernel-side implementation of add_custom (z = x + y).
 *
 * The 2-D ND inputs are contiguous and are processed as a flat vector.  Each
 * AI Vector core owns one aligned slice of the flat vector.  The slice is
 * double-buffered through the Unified Buffer (UB):
 *
 *   GM(x, y) --MTE2--> UB --VECTOR Add--> UB --MTE3--> GM(z)
 *
 * Full 32-byte tiles use DataCopy.  The final, possibly unaligned, tile uses
 * DataCopyPad so that no out-of-bounds global-memory access can happen.
 */

#include "kernel_operator.h"

#include "add_custom_tiling.h"

using namespace AscendC;
using namespace optiling;

namespace {

constexpr int32_t kBufferNum = 2;        // double buffering
constexpr uint32_t kDefaultTileLength = 4096U;  // 8 KiB per fp16 buffer

}  // namespace

class KernelAddCustom {
public:
    __aicore__ inline KernelAddCustom() {}

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, GM_ADDR z,
                                const AddCustomTilingData& tilingData)
    {
        blockIndex_ = static_cast<uint32_t>(GetBlockIdx());
        blockNum_ = GetBlockNum();
        totalLength_ = tilingData.totalLength;
        blockLength_ = tilingData.blockLength;
        tileLength_ = tilingData.tileLength;
        coreLength_ = 0U;

        if (totalLength_ == 0U || blockLength_ == 0U ||
            blockNum_ == 0U || blockIndex_ >= blockNum_) {
            return;
        }

        const uint64_t startOffset =
            static_cast<uint64_t>(blockIndex_) * static_cast<uint64_t>(blockLength_);
        if (startOffset >= static_cast<uint64_t>(totalLength_)) {
            return;
        }

        const uint64_t remaining =
            static_cast<uint64_t>(totalLength_) - startOffset;
        coreLength_ = static_cast<uint32_t>(
            remaining < static_cast<uint64_t>(blockLength_)
                ? remaining
                : static_cast<uint64_t>(blockLength_));

        if (tileLength_ == 0U) {
            tileLength_ = kDefaultTileLength;
        }

        xGm_.SetGlobalBuffer((__gm__ half*)x + startOffset, coreLength_);
        yGm_.SetGlobalBuffer((__gm__ half*)y + startOffset, coreLength_);
        zGm_.SetGlobalBuffer((__gm__ half*)z + startOffset, coreLength_);

        pipe_.InitBuffer(inQueueX_, kBufferNum, tileLength_ * sizeof(half));
        pipe_.InitBuffer(inQueueY_, kBufferNum, tileLength_ * sizeof(half));
        pipe_.InitBuffer(outQueueZ_, kBufferNum, tileLength_ * sizeof(half));
    }

    __aicore__ inline void Process()
    {
        if (coreLength_ == 0U || tileLength_ == 0U) {
            return;
        }

        uint32_t offset = 0U;
        while (offset < coreLength_) {
            uint32_t count = tileLength_;
            if (coreLength_ - offset < tileLength_) {
                count = coreLength_ - offset;
            }
            CopyIn(offset, count);
            Compute(count);
            CopyOut(offset, count);
            offset += count;
        }
    }

private:
    __aicore__ inline void CopyIn(uint32_t offset, uint32_t count)
    {
        LocalTensor<half> xLocal = inQueueX_.AllocTensor<half>();
        LocalTensor<half> yLocal = inQueueY_.AllocTensor<half>();

        if (count == tileLength_) {
            // tileLength_ is a multiple of 16 elements, so this path is
            // 32-byte aligned and can use the faster DataCopy interface.
            DataCopy(xLocal, xGm_[offset], count);
            DataCopy(yLocal, yGm_[offset], count);
        } else {
            // Tail tile: transfer exactly count elements.  No padding is
            // required because Add also receives the exact count.
            const uint32_t bytes = count * static_cast<uint32_t>(sizeof(half));
            DataCopyExtParams copyParams{1U, bytes, 0U, 0U, 0U};
            DataCopyPadExtParams<half> padParams;
            padParams.isPad = false;
            padParams.leftPadding = 0;
            padParams.rightPadding = 0;
            DataCopyPad(xLocal, xGm_[offset], copyParams, padParams);
            DataCopyPad(yLocal, yGm_[offset], copyParams, padParams);
        }

        inQueueX_.EnQue(xLocal);
        inQueueY_.EnQue(yLocal);
    }

    __aicore__ inline void Compute(uint32_t count)
    {
        LocalTensor<half> xLocal = inQueueX_.DeQue<half>();
        LocalTensor<half> yLocal = inQueueY_.DeQue<half>();
        LocalTensor<half> zLocal = outQueueZ_.AllocTensor<half>();

        Add(zLocal, xLocal, yLocal, count);
        outQueueZ_.EnQue(zLocal);

        inQueueX_.FreeTensor(xLocal);
        inQueueY_.FreeTensor(yLocal);
    }

    __aicore__ inline void CopyOut(uint32_t offset, uint32_t count)
    {
        LocalTensor<half> zLocal = outQueueZ_.DeQue<half>();

        if (count == tileLength_) {
            DataCopy(zGm_[offset], zLocal, count);
        } else {
            const uint32_t bytes = count * static_cast<uint32_t>(sizeof(half));
            DataCopyExtParams copyParams{1U, bytes, 0U, 0U, 0U};
            DataCopyPad(zGm_[offset], zLocal, copyParams);
        }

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

    uint32_t blockIndex_ = 0U;
    uint32_t blockNum_ = 0U;
    uint32_t totalLength_ = 0U;
    uint32_t blockLength_ = 0U;
    uint32_t tileLength_ = 0U;
    uint32_t coreLength_ = 0U;
};

extern "C" __global__ __aicore__ void add_custom(GM_ADDR x, GM_ADDR y, GM_ADDR z,
                                                 GM_ADDR workspace, GM_ADDR tiling)
{
    (void)workspace;
    GET_TILING_DATA(tilingData, tiling);

    KernelAddCustom op;
    op.Init(x, y, z, tilingData);
    op.Process();
}
