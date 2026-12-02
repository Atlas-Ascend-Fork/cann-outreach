/*!
 * \file clip_by_value.h
 * \brief ClipByValue 算子 kernel 类定义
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
constexpr int64_t ALIGN_ELEMS = 32;

template <typename T>
class ClipByValue {
public:
    __aicore__ inline ClipByValue() {}
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR clip_value_min, GM_ADDR clip_value_max,
                                GM_ADDR y, const ClipByValueTilingData* tilingData);
    __aicore__ inline void Process();

private:
    __aicore__ inline void CopyIn(int64_t progress, int64_t currentNum);
    __aicore__ inline void Compute(int64_t currentNum);
    __aicore__ inline void CopyOut(int64_t progress, int64_t currentNum);

    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueueX;
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueueMin;
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueueMax;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outputQueueY;

    GlobalTensor<T> inputGMX;
    GlobalTensor<T> inputGMMin;
    GlobalTensor<T> inputGMMax;
    GlobalTensor<T> outputGMY;

    int64_t totalNum_ = 0;
    int64_t blockLength_ = 0;
    int64_t ubLength_ = 0;
};

template <typename T>
__aicore__ inline void ClipByValue<T>::Init(
    GM_ADDR x, GM_ADDR clip_value_min, GM_ADDR clip_value_max, GM_ADDR y,
    const ClipByValueTilingData* tilingData)
{
    totalNum_ = tilingData->totalNum;
    blockLength_ = tilingData->blockFactor;
    ubLength_ = tilingData->ubFactor;

    int64_t blockOffset = static_cast<int64_t>(GetBlockIdx()) * blockLength_;
    int64_t safeOffset = blockOffset < totalNum_ ? blockOffset : totalNum_;
    int64_t validBlockLength = totalNum_ - safeOffset;
    if (validBlockLength > blockLength_) {
        validBlockLength = blockLength_;
    }

    inputGMX.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x) + safeOffset, validBlockLength);
    inputGMMin.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(clip_value_min) + safeOffset, validBlockLength);
    inputGMMax.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(clip_value_max) + safeOffset, validBlockLength);
    outputGMY.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(y) + safeOffset, validBlockLength);

    uint32_t bufferBytes = static_cast<uint32_t>(ubLength_ * sizeof(T));
    pipe.InitBuffer(inputQueueX, BUFFER_NUM, bufferBytes);
    pipe.InitBuffer(inputQueueMin, BUFFER_NUM, bufferBytes);
    pipe.InitBuffer(inputQueueMax, BUFFER_NUM, bufferBytes);
    pipe.InitBuffer(outputQueueY, BUFFER_NUM, bufferBytes);
}

template <typename T>
__aicore__ inline void ClipByValue<T>::CopyIn(int64_t progress, int64_t currentNum)
{
    LocalTensor<T> xLocal = inputQueueX.AllocTensor<T>();
    LocalTensor<T> minLocal = inputQueueMin.AllocTensor<T>();
    LocalTensor<T> maxLocal = inputQueueMax.AllocTensor<T>();

    DataCopy(xLocal, inputGMX[progress], static_cast<uint32_t>(currentNum));
    DataCopy(minLocal, inputGMMin[progress], static_cast<uint32_t>(currentNum));
    DataCopy(maxLocal, inputGMMax[progress], static_cast<uint32_t>(currentNum));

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

    // y = max(min(x, clip_value_max), clip_value_min)
    Min(yLocal, xLocal, maxLocal, static_cast<uint32_t>(currentNum));
    Max(yLocal, yLocal, minLocal, static_cast<uint32_t>(currentNum));

    outputQueueY.EnQue(yLocal);
    inputQueueX.FreeTensor(xLocal);
    inputQueueMin.FreeTensor(minLocal);
    inputQueueMax.FreeTensor(maxLocal);
}

template <typename T>
__aicore__ inline void ClipByValue<T>::CopyOut(int64_t progress, int64_t currentNum)
{
    LocalTensor<T> yLocal = outputQueueY.DeQue<T>();
    DataCopy(outputGMY[progress], yLocal, static_cast<uint32_t>(currentNum));
    outputQueueY.FreeTensor(yLocal);
}

template <typename T>
__aicore__ inline void ClipByValue<T>::Process()
{
    int64_t blockOffset = static_cast<int64_t>(GetBlockIdx()) * blockLength_;
    int64_t blockNum = totalNum_ - blockOffset;
    if (blockNum <= 0) {
        return;
    }
    if (blockNum > blockLength_) {
        blockNum = blockLength_;
    }

    for (int64_t progress = 0; progress < blockNum; progress += ubLength_) {
        int64_t currentNum = blockNum - progress;
        if (currentNum > ubLength_) {
            currentNum = ubLength_;
        }
        CopyIn(progress, currentNum);
        Compute(currentNum);
        CopyOut(progress, currentNum);
    }
}
} // namespace NsClipByValue
#endif // CLIPBYVALUE_H
