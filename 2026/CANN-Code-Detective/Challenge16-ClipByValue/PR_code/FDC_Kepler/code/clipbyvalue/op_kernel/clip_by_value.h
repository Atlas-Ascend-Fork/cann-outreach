/*!
 * \file clip_by_value.h
 * \brief ClipByValue operator kernel implementation
 */

#ifndef CLIPBYVALUE_H
#define CLIPBYVALUE_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "clip_by_value_tiling_data.h"
#include "clip_by_value_tiling_key.h"

namespace NsClipByValue {

using namespace AscendC;

constexpr int32_t BUFFER_NUM = 2;

template <typename T>
class ClipByValue {
public:
    __aicore__ inline ClipByValue(){};

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR clip_value_min, GM_ADDR clip_value_max, GM_ADDR y,
                                const ClipByValueTilingData* tilingData);
    __aicore__ inline void Process();

private:
    __aicore__ inline void CopyIn(int64_t progress, int64_t currentNum);
    __aicore__ inline void CopyOut(int64_t progress, int64_t currentNum);
    __aicore__ inline void Compute(int64_t currentNum);

private:
    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueueX;
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueueMin;
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueueMax;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outputQueueY;

    GlobalTensor<T> inputGMX;
    GlobalTensor<T> inputGMMin;
    GlobalTensor<T> inputGMMax;
    GlobalTensor<T> outputGMY;

    int64_t blockLength_ = 0;
    int64_t ubLength_ = 0;
};

template <typename T>
__aicore__ inline void ClipByValue<T>::Init(GM_ADDR x, GM_ADDR clip_value_min, GM_ADDR clip_value_max, GM_ADDR y,
                                            const ClipByValueTilingData* tilingData)
{
    const int64_t totalNum = tilingData->totalNum;
    const int64_t blockFactor = tilingData->blockFactor;
    const int64_t blockStart = static_cast<int64_t>(GetBlockIdx()) * blockFactor;

    // Each block handles its own slice of the input.
    blockLength_ = totalNum - blockStart;
    if (blockLength_ < 0) {
        blockLength_ = 0;
    } else if (blockLength_ > blockFactor) {
        blockLength_ = blockFactor;
    }
    ubLength_ = tilingData->ubFactor;

    inputGMX.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x) + blockStart, blockLength_);
    inputGMMin.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(clip_value_min) + blockStart, blockLength_);
    inputGMMax.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(clip_value_max) + blockStart, blockLength_);
    outputGMY.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(y) + blockStart, blockLength_);

    pipe.InitBuffer(inputQueueX, BUFFER_NUM, ubLength_ * static_cast<int64_t>(sizeof(T)));
    pipe.InitBuffer(inputQueueMin, BUFFER_NUM, ubLength_ * static_cast<int64_t>(sizeof(T)));
    pipe.InitBuffer(inputQueueMax, BUFFER_NUM, ubLength_ * static_cast<int64_t>(sizeof(T)));
    pipe.InitBuffer(outputQueueY, BUFFER_NUM, ubLength_ * static_cast<int64_t>(sizeof(T)));
}

template <typename T>
__aicore__ inline void ClipByValue<T>::CopyIn(int64_t progress, int64_t currentNum)
{
    LocalTensor<T> xLocal = inputQueueX.AllocTensor<T>();
    LocalTensor<T> minLocal = inputQueueMin.AllocTensor<T>();
    LocalTensor<T> maxLocal = inputQueueMax.AllocTensor<T>();

    // The tail block may not be 32Byte aligned, so use DataCopyPad.
    DataCopyExtParams copyParams{1, static_cast<uint32_t>(currentNum * static_cast<int64_t>(sizeof(T))), 0, 0, 0};
    DataCopyPadExtParams<T> padParams{false, 0, 0, 0};
    DataCopyPad(xLocal, inputGMX[static_cast<uint32_t>(progress)], copyParams, padParams);
    DataCopyPad(minLocal, inputGMMin[static_cast<uint32_t>(progress)], copyParams, padParams);
    DataCopyPad(maxLocal, inputGMMax[static_cast<uint32_t>(progress)], copyParams, padParams);

    inputQueueX.EnQue(xLocal);
    inputQueueMin.EnQue(minLocal);
    inputQueueMax.EnQue(maxLocal);
}

template <typename T>
__aicore__ inline void ClipByValue<T>::Compute(int64_t currentNum)
{
    LocalTensor<T> xLocal = inputQueueX.DeQue<T>();
    LocalTensor<T> minLocal = inputQueueMin.DeQue<T>();
    LocalTensor<T> maxLocal = inputQueueMax.DeQue<T>();
    LocalTensor<T> yLocal = outputQueueY.AllocTensor<T>();

    const uint32_t calCount = static_cast<uint32_t>(currentNum);

    // y = max(min(x, clip_value_max), clip_value_min)
    Min(yLocal, xLocal, maxLocal, calCount);
    Max(yLocal, yLocal, minLocal, calCount);

    outputQueueY.EnQue<T>(yLocal);
    inputQueueX.FreeTensor(xLocal);
    inputQueueMin.FreeTensor(minLocal);
    inputQueueMax.FreeTensor(maxLocal);
}

template <typename T>
__aicore__ inline void ClipByValue<T>::CopyOut(int64_t progress, int64_t currentNum)
{
    LocalTensor<T> yLocal = outputQueueY.DeQue<T>();

    DataCopyExtParams copyParams{1, static_cast<uint32_t>(currentNum * static_cast<int64_t>(sizeof(T))), 0, 0, 0};
    DataCopyPad(outputGMY[static_cast<uint32_t>(progress)], yLocal, copyParams);

    outputQueueY.FreeTensor(yLocal);
}

template <typename T>
__aicore__ inline void ClipByValue<T>::Process()
{
    int64_t offset = 0;
    while (offset < blockLength_) {
        int64_t currentNum = blockLength_ - offset;
        if (currentNum > ubLength_) {
            currentNum = ubLength_;
        }
        CopyIn(offset, currentNum);
        Compute(currentNum);
        CopyOut(offset, currentNum);
        offset += currentNum;
    }
}

} // namespace NsClipByValue
#endif // CLIPBYVALUE_H