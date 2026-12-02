/**
 * @file add_custom.cpp
 *
 * Kernel side implementation of the AddCustom operator.
 *
 * Each AI vector core receives one contiguous 32-byte-aligned slice of the
 * flattened [N2, N1] tensor. A slice is moved to UB tile by tile and the
 * element-wise add is performed with AscendC::Add. DataCopyPad is used so that
 * the last tile and arbitrary 2-D shapes are handled correctly even when the
 * element count is not a multiple of the 32-byte block size.
 */

#include "kernel_operator.h"

// TilingData is shared with the host implementation. Keeping a single
// definition avoids the host and kernel layouts drifting apart.
#include "../op_host/add_custom_tiling.h"

using namespace AscendC;

constexpr int32_t BUFFER_NUM = 2;
constexpr uint32_t ELEMENTS_PER_32B = 16U;

class KernelAdd {
public:
    __aicore__ inline KernelAdd() {}

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, GM_ADDR z,
                                uint32_t totalLength, uint32_t tileLength)
    {
        blockLength_ = 0;
        tileLength_ = tileLength;

        const uint32_t blockNum = static_cast<uint32_t>(AscendC::GetBlockNum());
        const uint32_t blockIdx = static_cast<uint32_t>(AscendC::GetBlockIdx());
        if (blockNum == 0 || totalLength == 0 || tileLength_ == 0) {
            return;
        }

        // Align the per-core stride to 32 bytes. Every core therefore starts at
        // an aligned GM address; only the last core may have a shorter slice.
        uint64_t blockStride64 =
            (static_cast<uint64_t>(totalLength) + static_cast<uint64_t>(blockNum) - 1U) / blockNum;
        blockStride64 = ((blockStride64 + ELEMENTS_PER_32B - 1U) / ELEMENTS_PER_32B) * ELEMENTS_PER_32B;

        const uint64_t offset64 = blockStride64 * static_cast<uint64_t>(blockIdx);
        if (offset64 >= static_cast<uint64_t>(totalLength)) {
            return;
        }

        const uint64_t remain64 = static_cast<uint64_t>(totalLength) - offset64;
        blockLength_ = static_cast<uint32_t>(blockStride64 < remain64 ? blockStride64 : remain64);
        if (blockLength_ == 0) {
            return;
        }

        const uint32_t offset = static_cast<uint32_t>(offset64);
        xGm_.SetGlobalBuffer((__gm__ DTYPE_X *)x + offset, blockLength_);
        yGm_.SetGlobalBuffer((__gm__ DTYPE_Y *)y + offset, blockLength_);
        zGm_.SetGlobalBuffer((__gm__ DTYPE_Z *)z + offset, blockLength_);

        pipe_.InitBuffer(inQueueX_, BUFFER_NUM,
                         static_cast<uint32_t>(tileLength_ * sizeof(DTYPE_X)));
        pipe_.InitBuffer(inQueueY_, BUFFER_NUM,
                         static_cast<uint32_t>(tileLength_ * sizeof(DTYPE_Y)));
        pipe_.InitBuffer(outQueueZ_, BUFFER_NUM,
                         static_cast<uint32_t>(tileLength_ * sizeof(DTYPE_Z)));
    }

    __aicore__ inline void Process()
    {
        if (blockLength_ == 0) {
            return;
        }

        const uint32_t loopCount = (blockLength_ + tileLength_ - 1U) / tileLength_;
        for (uint32_t i = 0; i < loopCount; ++i) {
            const uint32_t offset = i * tileLength_;
            uint32_t length = blockLength_ - offset;
            if (length > tileLength_) {
                length = tileLength_;
            }

            CopyIn(offset, length);
            Compute(length);
            CopyOut(offset, length);
        }
    }

private:
    __aicore__ inline void CopyIn(uint32_t offset, uint32_t length)
    {
        LocalTensor<DTYPE_X> xLocal = inQueueX_.AllocTensor<DTYPE_X>();
        LocalTensor<DTYPE_Y> yLocal = inQueueY_.AllocTensor<DTYPE_Y>();

        DataCopyExtParams copyParams;
        copyParams.blockCount = 1;
        copyParams.blockLen = static_cast<uint32_t>(length * sizeof(DTYPE_X));
        copyParams.srcStride = 0;
        copyParams.dstStride = 0;
        copyParams.rsv = 0;

        DataCopyPadExtParams<DTYPE_X> padParams;
        padParams.isPad = false;
        padParams.leftPadding = 0;
        padParams.rightPadding = 0;
        padParams.paddingValue = static_cast<DTYPE_X>(0);

        DataCopyPad(xLocal, xGm_[offset], copyParams, padParams);
        DataCopyPad(yLocal, yGm_[offset], copyParams, padParams);

        inQueueX_.EnQue(xLocal);
        inQueueY_.EnQue(yLocal);
    }

    __aicore__ inline void Compute(uint32_t length)
    {
        LocalTensor<DTYPE_X> xLocal = inQueueX_.DeQue<DTYPE_X>();
        LocalTensor<DTYPE_Y> yLocal = inQueueY_.DeQue<DTYPE_Y>();
        LocalTensor<DTYPE_Z> zLocal = outQueueZ_.AllocTensor<DTYPE_Z>();

        Add(zLocal, xLocal, yLocal, length);

        outQueueZ_.EnQue(zLocal);
        inQueueX_.FreeTensor(xLocal);
        inQueueY_.FreeTensor(yLocal);
    }

    __aicore__ inline void CopyOut(uint32_t offset, uint32_t length)
    {
        LocalTensor<DTYPE_Z> zLocal = outQueueZ_.DeQue<DTYPE_Z>();

        DataCopyExtParams copyParams;
        copyParams.blockCount = 1;
        copyParams.blockLen = static_cast<uint32_t>(length * sizeof(DTYPE_Z));
        copyParams.srcStride = 0;
        copyParams.dstStride = 0;
        copyParams.rsv = 0;

        DataCopyPad(zGm_[offset], zLocal, copyParams);
        outQueueZ_.FreeTensor(zLocal);
    }

private:
    TPipe pipe_;
    TQue<TPosition::VECIN, BUFFER_NUM> inQueueX_;
    TQue<TPosition::VECIN, BUFFER_NUM> inQueueY_;
    TQue<TPosition::VECOUT, BUFFER_NUM> outQueueZ_;

    GlobalTensor<DTYPE_X> xGm_;
    GlobalTensor<DTYPE_Y> yGm_;
    GlobalTensor<DTYPE_Z> zGm_;

    uint32_t blockLength_;
    uint32_t tileLength_;
};

extern "C" __global__ __aicore__ void add_custom(GM_ADDR x, GM_ADDR y, GM_ADDR z,
                                                GM_ADDR workspace, GM_ADDR tiling)
{
    (void)workspace;
    REGISTER_TILING_DEFAULT(AddCustomTilingData);
    GET_TILING_DATA(tilingData, tiling);

    KernelAdd op;
    op.Init(x, y, z, tilingData.totalLength, tilingData.tileLength);
    op.Process();
}
