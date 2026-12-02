/*!
 * \file clip_by_value.h
 * \brief ClipByValue 算子 kernel 类定义（草稿）
 */

#ifndef CLIP_BY_VALUE_H
#define CLIP_BY_VALUE_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "clip_by_value_tiling_data.h"
#include "clip_by_value_tiling_key.h"

namespace NsClipByValue {

using namespace AscendC;

constexpr int32_t BUFFER_NUM = 2;
constexpr int64_t VEC_BYTES = 256;

template <typename T>
class ClipByValue {
public:
    __aicore__ inline ClipByValue(){};

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR minValue, GM_ADDR maxValue, GM_ADDR y,
                                const ClipByValueTilingData* tilingData);
    __aicore__ inline void Process();

private:
    __aicore__ inline void CopyIn(int64_t progress, int64_t currentNum);
    __aicore__ inline void Compute(int64_t currentNum);
    __aicore__ inline void CopyOut(int64_t progress, int64_t currentNum);

    __aicore__ inline int64_t AlignUp(int64_t v, int64_t a)
    {
        return (v + a - 1) / a * a;
    }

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
    int64_t alignElems_ = 1;
};

template <typename T>
__aicore__ inline void ClipByValue<T>::Init(GM_ADDR x, GM_ADDR minValue, GM_ADDR maxValue, GM_ADDR y,
                                            const ClipByValueTilingData* tilingData)
{
    alignElems_ = VEC_BYTES / static_cast<int64_t>(sizeof(T)); // float:64, half:128

    const int64_t totalLength = (tilingData->totalNum > 0)
                                    ? tilingData->totalNum
                                    : tilingData->blockFactor; // 兼容只填了部分字段的 fixture
    const int64_t blockFactor = (tilingData->blockFactor > 0) ? tilingData->blockFactor : totalLength;
    ubLength_ = (tilingData->ubFactor > 0) ? tilingData->ubFactor : blockFactor;
    if (ubLength_ <= 0) {
        ubLength_ = alignElems_;
    }

    const int64_t blockIdx = static_cast<int64_t>(GetBlockIdx());
    const int64_t offset = blockIdx * blockFactor;
    if (offset >= totalLength) {
        return;
    }
    const int64_t remain = totalLength - offset;
    blockLength_ = (remain < blockFactor) ? remain : blockFactor;
    if (blockLength_ <= 0) {
        return;
    }
    if (ubLength_ > blockLength_) {
        ubLength_ = AlignUp(blockLength_, alignElems_);
    }
    if (ubLength_ < alignElems_) {
        ubLength_ = alignElems_;
    }
    ubLength_ = AlignUp(ubLength_, alignElems_);

    const int64_t gmLength = AlignUp(blockLength_, alignElems_);
    inputGMX.SetGlobalBuffer((__gm__ T*)x + offset, gmLength);
    inputGMMin.SetGlobalBuffer((__gm__ T*)minValue + offset, gmLength);
    inputGMMax.SetGlobalBuffer((__gm__ T*)maxValue + offset, gmLength);
    outputGMY.SetGlobalBuffer((__gm__ T*)y + offset, gmLength);

    const uint32_t bufferBytes = static_cast<uint32_t>(ubLength_ * static_cast<int64_t>(sizeof(T)));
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
    const int64_t offset = progress * ubLength_;
    const int64_t copyNum = AlignUp(currentNum, alignElems_);
    DataCopy(xLocal, inputGMX[offset], static_cast<uint32_t>(copyNum));
    DataCopy(minLocal, inputGMMin[offset], static_cast<uint32_t>(copyNum));
    DataCopy(maxLocal, inputGMMax[offset], static_cast<uint32_t>(copyNum));
    inputQueueX.EnQue(xLocal);
    inputQueueMin.EnQue(minLocal);
    inputQueueMax.EnQue(maxLocal);
}

template <typename T>
__aicore__ inline void ClipByValue<T>::Compute(int64_t currentNum)
{
    const uint32_t count = static_cast<uint32_t>(AlignUp(currentNum, alignElems_));
    LocalTensor<T> xLocal = inputQueueX.DeQue<T>();
    LocalTensor<T> minLocal = inputQueueMin.DeQue<T>();
    LocalTensor<T> maxLocal = inputQueueMax.DeQue<T>();
    LocalTensor<T> yLocal = outputQueueY.AllocTensor<T>();

    // y = max(min(x, clip_value_max), clip_value_min)，输出 Tensor 复用作中间结果
    Min(yLocal, xLocal, maxLocal, count);
    Max(yLocal, yLocal, minLocal, count);

    outputQueueY.EnQue(yLocal);
    inputQueueX.FreeTensor(xLocal);
    inputQueueMin.FreeTensor(minLocal);
    inputQueueMax.FreeTensor(maxLocal);
}

template <typename T>
__aicore__ inline void ClipByValue<T>::CopyOut(int64_t progress, int64_t currentNum)
{
    LocalTensor<T> yLocal = outputQueueY.DeQue<T>();
    DataCopy(outputGMY[progress * ubLength_], yLocal, static_cast<uint32_t>(currentNum));
    outputQueueY.FreeTensor(yLocal);
}

template <typename T>
__aicore__ inline void ClipByValue<T>::Process()
{
    if (blockLength_ <= 0) {
        return;
    }
    const int64_t loopCount = (blockLength_ + ubLength_ - 1) / ubLength_;
    for (int64_t progress = 0; progress < loopCount; ++progress) {
        const int64_t remain = blockLength_ - progress * ubLength_;
        const int64_t currentNum = (remain < ubLength_) ? remain : ubLength_;
        CopyIn(progress, currentNum);
        Compute(currentNum);
        CopyOut(progress, currentNum);
    }
}

} // namespace NsClipByValue
#endif // CLIP_BY_VALUE_H
