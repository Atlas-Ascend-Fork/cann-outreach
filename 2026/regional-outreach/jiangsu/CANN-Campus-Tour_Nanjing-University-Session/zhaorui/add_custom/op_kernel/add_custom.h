#ifndef ADD_CUSTOM_H
#define ADD_CUSTOM_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"

#include "add_custom_tiling_data.h"
#include "add_custom_tiling_key.h"

namespace NsAddCustom {

using namespace AscendC;

constexpr int32_t BUFFER_NUM = 2;

template <typename T>
class AddCustom {
public:
    __aicore__ inline AddCustom() = default;

    __aicore__ inline void Init(
        GM_ADDR x,
        GM_ADDR y,
        GM_ADDR z,
        const AddCustomTilingData* tilingData)
    {
        totalLength_ = tilingData->totalLength;
        tileLength_ = tilingData->tileLength;

        const uint32_t blockNum = GetBlockNum();
        const uint32_t blockIdx = GetBlockIdx();
        const uint32_t baseLength = totalLength_ / blockNum;
        const uint32_t remainder = totalLength_ % blockNum;

        if (blockIdx < remainder) {
            blockStart_ = blockIdx * (baseLength + 1U);
            blockLength_ = baseLength + 1U;
        } else {
            blockStart_ =
                remainder * (baseLength + 1U) +
                (blockIdx - remainder) * baseLength;
            blockLength_ = baseLength;
        }

        inputGmX_.SetGlobalBuffer(
            reinterpret_cast<__gm__ T*>(x) + blockStart_, blockLength_);
        inputGmY_.SetGlobalBuffer(
            reinterpret_cast<__gm__ T*>(y) + blockStart_, blockLength_);
        outputGmZ_.SetGlobalBuffer(
            reinterpret_cast<__gm__ T*>(z) + blockStart_, blockLength_);

        pipe_.InitBuffer(
            inputQueueX_, BUFFER_NUM, tileLength_ * sizeof(T));
        pipe_.InitBuffer(
            inputQueueY_, BUFFER_NUM, tileLength_ * sizeof(T));
        pipe_.InitBuffer(
            outputQueueZ_, BUFFER_NUM, tileLength_ * sizeof(T));

        tileCount_ =
            (blockLength_ + tileLength_ - 1U) / tileLength_;
    }

    __aicore__ inline void Process()
    {
        for (uint32_t tileIdx = 0; tileIdx < tileCount_; ++tileIdx) {
            const uint32_t offset = tileIdx * tileLength_;
            const uint32_t tileSize =
                (tileIdx + 1U == tileCount_)
                    ? (blockLength_ - offset)
                    : tileLength_;

            CopyIn(tileIdx, tileSize);
            Compute(tileSize);
            CopyOut(tileIdx, tileSize);
        }
    }

private:
    __aicore__ inline void CopyIn(
        uint32_t tileIdx,
        uint32_t tileSize)
    {
        LocalTensor<T> xLocal = inputQueueX_.AllocTensor<T>();
        LocalTensor<T> yLocal = inputQueueY_.AllocTensor<T>();

        DataCopyExtParams copyParams{
            1U,
            static_cast<uint32_t>(tileSize * sizeof(T)),
            0U,
            0U,
            0U};
        DataCopyPadExtParams<T> padParams{false, 0U, 0U, 0U};

        DataCopyPad(
            xLocal,
            inputGmX_[tileIdx * tileLength_],
            copyParams,
            padParams);
        DataCopyPad(
            yLocal,
            inputGmY_[tileIdx * tileLength_],
            copyParams,
            padParams);

        inputQueueX_.EnQue(xLocal);
        inputQueueY_.EnQue(yLocal);
    }

    __aicore__ inline void Compute(uint32_t tileSize)
    {
        LocalTensor<T> xLocal = inputQueueX_.DeQue<T>();
        LocalTensor<T> yLocal = inputQueueY_.DeQue<T>();
        LocalTensor<T> zLocal = outputQueueZ_.AllocTensor<T>();

        AscendC::Add(zLocal, xLocal, yLocal, tileSize);

        outputQueueZ_.EnQue<T>(zLocal);
        inputQueueX_.FreeTensor(xLocal);
        inputQueueY_.FreeTensor(yLocal);
    }

    __aicore__ inline void CopyOut(
        uint32_t tileIdx,
        uint32_t tileSize)
    {
        LocalTensor<T> zLocal = outputQueueZ_.DeQue<T>();
        DataCopyExtParams copyParams{
            1U,
            static_cast<uint32_t>(tileSize * sizeof(T)),
            0U,
            0U,
            0U};
        DataCopyPad(
            outputGmZ_[tileIdx * tileLength_],
            zLocal,
            copyParams);
        outputQueueZ_.FreeTensor(zLocal);
    }

private:
    TPipe pipe_;
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueueX_;
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueueY_;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outputQueueZ_;

    GlobalTensor<T> inputGmX_;
    GlobalTensor<T> inputGmY_;
    GlobalTensor<T> outputGmZ_;

    uint32_t totalLength_ = 0U;
    uint32_t tileLength_ = 0U;
    uint32_t blockStart_ = 0U;
    uint32_t blockLength_ = 0U;
    uint32_t tileCount_ = 0U;
};

}  // namespace NsAddCustom

#endif  // ADD_CUSTOM_H
