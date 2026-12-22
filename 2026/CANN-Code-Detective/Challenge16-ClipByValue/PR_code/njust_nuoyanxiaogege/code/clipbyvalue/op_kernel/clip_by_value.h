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

template <typename T>
class ClipByValue {
public:
    __aicore__ inline ClipByValue(){};

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR clip_value_min, GM_ADDR clip_value_max, GM_ADDR y, const ClipByValueTilingData* tilingData);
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
__aicore__ inline void ClipByValue<T>::Init(GM_ADDR x, GM_ADDR clip_value_min, GM_ADDR clip_value_max, GM_ADDR y, const ClipByValueTilingData* tilingData)
{
    const int64_t start = static_cast<int64_t>(GetBlockIdx()) * tilingData->blockFactor;
    const int64_t remaining = tilingData->totalNum - start;
    ubLength_ = tilingData->ubFactor;
    if (remaining <= 0 || ubLength_ <= 0) {
        return;
    }
    blockLength_ = remaining < tilingData->blockFactor ? remaining : tilingData->blockFactor;
    inputGMX.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x) + start, blockLength_);
    inputGMMin.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(clip_value_min) + start, blockLength_);
    inputGMMax.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(clip_value_max) + start, blockLength_);
    outputGMY.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(y) + start, blockLength_);
    const uint32_t tileBytes = static_cast<uint32_t>(ubLength_ * sizeof(T));
    pipe.InitBuffer(inputQueueX, BUFFER_NUM, tileBytes);
    pipe.InitBuffer(inputQueueMin, BUFFER_NUM, tileBytes);
    pipe.InitBuffer(inputQueueMax, BUFFER_NUM, tileBytes);
    pipe.InitBuffer(outputQueueY, BUFFER_NUM, tileBytes);
}

template <typename T>
__aicore__ inline void ClipByValue<T>::CopyIn(int64_t progress, int64_t currentNum)
{
    auto xLocal = inputQueueX.AllocTensor<T>();
    auto minLocal = inputQueueMin.AllocTensor<T>();
    auto maxLocal = inputQueueMax.AllocTensor<T>();
    if (currentNum % (32 / sizeof(T)) == 0) {
        DataCopy(xLocal, inputGMX[progress], currentNum);
        DataCopy(minLocal, inputGMMin[progress], currentNum);
        DataCopy(maxLocal, inputGMMax[progress], currentNum);
    } else {
        DataCopyExtParams copy{1, static_cast<uint32_t>(currentNum * sizeof(T)), 0, 0, 0};
        DataCopyPadExtParams<T> pad{};
        DataCopyPad(xLocal, inputGMX[progress], copy, pad);
        DataCopyPad(minLocal, inputGMMin[progress], copy, pad);
        DataCopyPad(maxLocal, inputGMMax[progress], copy, pad);
    }
    inputQueueX.EnQue(xLocal);
    inputQueueMin.EnQue(minLocal);
    inputQueueMax.EnQue(maxLocal);
}

template <typename T>
__aicore__ inline void ClipByValue<T>::Compute(int64_t currentNum)
{
    auto xLocal = inputQueueX.DeQue<T>();
    auto minLocal = inputQueueMin.DeQue<T>();
    auto maxLocal = inputQueueMax.DeQue<T>();
    auto yLocal = outputQueueY.AllocTensor<T>();
    const int32_t count = static_cast<int32_t>(currentNum);
    Min(yLocal, xLocal, maxLocal, count);
    PipeBarrier<PIPE_V>();
    Max(yLocal, minLocal, yLocal, count);
    outputQueueY.EnQue(yLocal);
    inputQueueX.FreeTensor(xLocal);
    inputQueueMin.FreeTensor(minLocal);
    inputQueueMax.FreeTensor(maxLocal);
}

template <typename T>
__aicore__ inline void ClipByValue<T>::CopyOut(int64_t progress, int64_t currentNum)
{
    auto yLocal = outputQueueY.DeQue<T>();
    if (currentNum % (32 / sizeof(T)) == 0) {
        DataCopy(outputGMY[progress], yLocal, currentNum);
    } else {
        DataCopyExtParams copy{1, static_cast<uint32_t>(currentNum * sizeof(T)), 0, 0, 0};
        DataCopyPad(outputGMY[progress], yLocal, copy);
    }
    outputQueueY.FreeTensor(yLocal);
}

template <typename T>
__aicore__ inline void ClipByValue<T>::Process()
{
    for (int64_t offset = 0; offset < blockLength_; offset += ubLength_) {
        const int64_t remaining = blockLength_ - offset;
        const int64_t count = remaining < ubLength_ ? remaining : ubLength_;
        CopyIn(offset, count);
        Compute(count);
        CopyOut(offset, count);
    }
}

} // namespace NsClipByValue
#endif // CLIPBYVALUE_H
