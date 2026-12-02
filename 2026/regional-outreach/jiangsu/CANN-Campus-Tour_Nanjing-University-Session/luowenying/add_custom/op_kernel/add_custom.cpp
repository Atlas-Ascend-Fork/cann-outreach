/**
 * @file add_custom.cpp
 * @brief Ascend C kernel for add_custom: z = x + y (float16, ND, 2-D shape).
 */

#include "kernel_operator.h"

#include "add_custom_tiling.h"

using namespace AscendC;

namespace {

constexpr uint32_t kBufferNum = 2U;

}  // namespace

class KernelAdd {
public:
    __aicore__ inline KernelAdd() = default;

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, GM_ADDR z, uint32_t totalLength,
                                uint32_t blockLength, uint32_t tileLength, uint32_t tileNum)
    {
        const uint64_t blockOffset64 =
            static_cast<uint64_t>(GetBlockIdx()) * static_cast<uint64_t>(blockLength);
        if (totalLength == 0U || blockLength == 0U || tileLength == 0U ||
            blockOffset64 >= static_cast<uint64_t>(totalLength)) {
            active_ = false;
            return;
        }

        active_ = true;
        const uint32_t blockOffset = static_cast<uint32_t>(blockOffset64);
        blockLength_ = MinU32(blockLength, totalLength - blockOffset);
        tileLength_ = tileLength;
        const uint64_t neededTiles =
            (static_cast<uint64_t>(blockLength_) + tileLength_ - 1U) / tileLength_;
        tileNum_ = MinU32(tileNum, static_cast<uint32_t>(neededTiles));

        xGm_.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(x) + blockOffset, blockLength_);
        yGm_.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(y) + blockOffset, blockLength_);
        zGm_.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(z) + blockOffset, blockLength_);

        const uint32_t bufferBytes = tileLength_ * static_cast<uint32_t>(sizeof(half));
        pipe_.InitBuffer(inQueueX_, kBufferNum, bufferBytes);
        pipe_.InitBuffer(inQueueY_, kBufferNum, bufferBytes);
        pipe_.InitBuffer(outQueueZ_, kBufferNum, bufferBytes);
    }

    __aicore__ inline void Process()
    {
        if (!active_) {
            return;
        }
        for (uint32_t i = 0U; i < tileNum_; ++i) {
            CopyIn(i);
            Compute(i);
            CopyOut(i);
        }
    }

private:
    __aicore__ inline uint32_t MinU32(uint32_t lhs, uint32_t rhs) const
    {
        return lhs < rhs ? lhs : rhs;
    }

    __aicore__ inline uint32_t CountOfTile(uint32_t tileIndex) const
    {
        return MinU32(tileLength_, blockLength_ - tileIndex * tileLength_);
    }

    __aicore__ inline void CopyIn(uint32_t tileIndex)
    {
        const uint32_t offset = tileIndex * tileLength_;
        const uint32_t count = CountOfTile(tileIndex);
        const uint32_t copyBytes = count * static_cast<uint32_t>(sizeof(half));

        LocalTensor<half> xLocal = inQueueX_.AllocTensor<half>();
        LocalTensor<half> yLocal = inQueueY_.AllocTensor<half>();

        DataCopyExtParams copyParams{1U, copyBytes, 0U, 0U, 0U};
        DataCopyPadExtParams<half> padParams{false, 0U, 0U, 0};
        DataCopyPad(xLocal, xGm_[offset], copyParams, padParams);
        DataCopyPad(yLocal, yGm_[offset], copyParams, padParams);

        inQueueX_.EnQue(xLocal);
        inQueueY_.EnQue(yLocal);
    }

    __aicore__ inline void Compute(uint32_t tileIndex)
    {
        const uint32_t count = CountOfTile(tileIndex);
        LocalTensor<half> xLocal = inQueueX_.DeQue<half>();
        LocalTensor<half> yLocal = inQueueY_.DeQue<half>();
        LocalTensor<half> zLocal = outQueueZ_.AllocTensor<half>();

        AscendC::Add(zLocal, xLocal, yLocal, count);

        outQueueZ_.EnQue(zLocal);
        inQueueX_.FreeTensor(xLocal);
        inQueueY_.FreeTensor(yLocal);
    }

    __aicore__ inline void CopyOut(uint32_t tileIndex)
    {
        const uint32_t offset = tileIndex * tileLength_;
        const uint32_t count = CountOfTile(tileIndex);
        const uint32_t copyBytes = count * static_cast<uint32_t>(sizeof(half));

        LocalTensor<half> zLocal = outQueueZ_.DeQue<half>();
        DataCopyExtParams copyParams{1U, copyBytes, 0U, 0U, 0U};
        DataCopyPad(zGm_[offset], zLocal, copyParams);
        outQueueZ_.FreeTensor(zLocal);
    }

private:
    TPipe pipe_;
    TQue<QuePosition::VECIN, kBufferNum> inQueueX_;
    TQue<QuePosition::VECIN, kBufferNum> inQueueY_;
    TQue<QuePosition::VECOUT, kBufferNum> outQueueZ_;

    GlobalTensor<half> xGm_;
    GlobalTensor<half> yGm_;
    GlobalTensor<half> zGm_;

    bool active_{false};
    uint32_t blockLength_{0U};
    uint32_t tileLength_{0U};
    uint32_t tileNum_{0U};
};

extern "C" __global__ __aicore__ void add_custom(GM_ADDR x, GM_ADDR y, GM_ADDR z,
                                                  GM_ADDR workspace, GM_ADDR tiling)
{
    (void)workspace;
    GET_TILING_DATA(tilingData, tiling);

    KernelAdd op;
    op.Init(x, y, z, tilingData.totalLength, tilingData.blockLength, tilingData.tileLength,
            tilingData.tileNum);
    op.Process();
}
