/**
 * @file add_custom.cpp
 * @brief Ascend C kernel of add_custom.
 *
 * Computes z[i] = x[i] + y[i] for a contiguous float16 tensor. The operator is
 * split over AI Vector cores and every core processes its slice in double-buffered
 * tiles. DataCopyPad is used so a slice whose length is not a multiple of the
 * 32-byte vector block is still copied correctly; the padded lanes are never
 * written back to global memory.
 */

#include "kernel_operator.h"

#include "add_custom_tiling.h"

namespace {

constexpr uint32_t kBufferNum = 2U;
constexpr uint32_t kAlignElements = 16U; // 32 B / sizeof(float16)
constexpr uint32_t kMaxTileLength = 4096U;

__aicore__ inline uint64_t AlignUp64(uint64_t value, uint64_t align)
{
    return ((value + align - 1U) / align) * align;
}

__aicore__ inline uint32_t AlignUp32(uint32_t value, uint32_t align)
{
    return ((value + align - 1U) / align) * align;
}

class KernelAddCustom {
public:
    __aicore__ inline KernelAddCustom() {}

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, GM_ADDR z,
                                uint32_t totalLength, uint32_t tileLength)
    {
        if (totalLength == 0U || tileLength == 0U) {
            return;
        }

        // Defensive normalization: Host tiling already supplies an aligned,
        // bounded tile length. Keeping the bounds here also protects the UB
        // allocation if the tiling data is reused from another configuration.
        uint32_t normalizedTile = tileLength > kMaxTileLength ? kMaxTileLength : tileLength;
        normalizedTile = normalizedTile / kAlignElements * kAlignElements;
        if (normalizedTile == 0U) {
            normalizedTile = kAlignElements;
        }
        tileLength_ = normalizedTile;

        const uint32_t blockNum = AscendC::GetBlockNum();
        if (blockNum == 0U) {
            return;
        }
        const uint32_t blockIdx = AscendC::GetBlockIdx();

        // Each core gets a 16-element-aligned slice. This keeps every slice's
        // start address aligned for wide vector accesses, while the last core
        // simply receives fewer elements.
        const uint64_t perBlock =
            (static_cast<uint64_t>(totalLength) + blockNum - 1U) / blockNum;
        const uint64_t blockLength = AlignUp64(perBlock, kAlignElements);
        const uint64_t start = static_cast<uint64_t>(blockIdx) * blockLength;
        if (start >= static_cast<uint64_t>(totalLength)) {
            return;
        }

        uint64_t coreLength = static_cast<uint64_t>(totalLength) - start;
        if (coreLength > blockLength) {
            coreLength = blockLength;
        }

        coreOffset_ = static_cast<uint32_t>(start);
        coreLength_ = static_cast<uint32_t>(coreLength);

        xGm_.SetGlobalBuffer((__gm__ DTYPE_X *)x + coreOffset_, coreLength_);
        yGm_.SetGlobalBuffer((__gm__ DTYPE_Y *)y + coreOffset_, coreLength_);
        zGm_.SetGlobalBuffer((__gm__ DTYPE_Z *)z + coreOffset_, coreLength_);

        pipe_.InitBuffer(inQueueX_, kBufferNum, tileLength_ * sizeof(DTYPE_X));
        pipe_.InitBuffer(inQueueY_, kBufferNum, tileLength_ * sizeof(DTYPE_Y));
        pipe_.InitBuffer(outQueueZ_, kBufferNum, tileLength_ * sizeof(DTYPE_Z));
    }

    __aicore__ inline void Process()
    {
        if (coreLength_ == 0U) {
            return;
        }

        uint32_t progress = 0U;
        uint32_t remaining = coreLength_;
        while (remaining > 0U) {
            const uint32_t copyLength = remaining > tileLength_ ? tileLength_ : remaining;
            CopyIn(progress, copyLength);
            Compute(copyLength);
            CopyOut(progress, copyLength);

            progress += copyLength;
            remaining -= copyLength;
        }
    }

private:
    __aicore__ inline void CopyIn(uint32_t offset, uint32_t length)
    {
        AscendC::LocalTensor<DTYPE_X> xLocal = inQueueX_.AllocTensor<DTYPE_X>();
        AscendC::LocalTensor<DTYPE_Y> yLocal = inQueueY_.AllocTensor<DTYPE_Y>();

        AscendC::DataCopyExtParams copyParams{
            1U,
            static_cast<uint32_t>(length * sizeof(DTYPE_X)),
            0U,
            0U,
            0U
        };
        AscendC::DataCopyPadExtParams<DTYPE_X> padParams{
            true, 0U, 0U, static_cast<DTYPE_X>(0)
        };

        AscendC::DataCopyPad(xLocal, xGm_[offset], copyParams, padParams);
        AscendC::DataCopyPad(yLocal, yGm_[offset], copyParams, padParams);

        inQueueX_.EnQue(xLocal);
        inQueueY_.EnQue(yLocal);
    }

    __aicore__ inline void Compute(uint32_t length)
    {
        AscendC::LocalTensor<DTYPE_X> xLocal = inQueueX_.DeQue<DTYPE_X>();
        AscendC::LocalTensor<DTYPE_Y> yLocal = inQueueY_.DeQue<DTYPE_Y>();
        AscendC::LocalTensor<DTYPE_Z> zLocal = outQueueZ_.AllocTensor<DTYPE_Z>();

        // Length may not cover a complete 32-byte block. DataCopyPad has already
        // materialized the padded lanes in UB, so the vector instruction can run
        // over an aligned count; CopyOut writes only the valid element count.
        uint32_t alignedLength = AlignUp32(length, kAlignElements);
        if (alignedLength > tileLength_) {
            alignedLength = tileLength_;
        }
        AscendC::Add(zLocal, xLocal, yLocal, alignedLength);

        outQueueZ_.EnQue(zLocal);
        inQueueX_.FreeTensor(xLocal);
        inQueueY_.FreeTensor(yLocal);
    }

    __aicore__ inline void CopyOut(uint32_t offset, uint32_t length)
    {
        AscendC::LocalTensor<DTYPE_Z> zLocal = outQueueZ_.DeQue<DTYPE_Z>();
        AscendC::DataCopyExtParams copyParams{
            1U,
            static_cast<uint32_t>(length * sizeof(DTYPE_Z)),
            0U,
            0U,
            0U
        };
        AscendC::DataCopyPad(zGm_[offset], zLocal, copyParams);
        outQueueZ_.FreeTensor(zLocal);
    }

private:
    AscendC::TPipe pipe_;
    AscendC::TQue<AscendC::TPosition::VECIN, kBufferNum> inQueueX_;
    AscendC::TQue<AscendC::TPosition::VECIN, kBufferNum> inQueueY_;
    AscendC::TQue<AscendC::TPosition::VECOUT, kBufferNum> outQueueZ_;

    AscendC::GlobalTensor<DTYPE_X> xGm_;
    AscendC::GlobalTensor<DTYPE_Y> yGm_;
    AscendC::GlobalTensor<DTYPE_Z> zGm_;

    uint32_t coreOffset_ = 0U;
    uint32_t coreLength_ = 0U;
    uint32_t tileLength_ = 0U;
};

} // namespace

extern "C" __global__ __aicore__ void add_custom(GM_ADDR x, GM_ADDR y, GM_ADDR z,
                                                 GM_ADDR workspace, GM_ADDR tiling)
{
    (void)workspace;

    REGISTER_TILING_DEFAULT(AddCustomTilingData);
    GET_TILING_DATA(tilingData, tiling);

    KernelAddCustom op;
    op.Init(x, y, z, tilingData.totalLength, tilingData.tileLength);
    op.Process();
}
