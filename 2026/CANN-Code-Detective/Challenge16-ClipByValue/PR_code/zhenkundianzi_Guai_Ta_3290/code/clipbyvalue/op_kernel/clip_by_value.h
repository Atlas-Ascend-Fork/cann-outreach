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

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR clip_value_min, GM_ADDR clip_value_max,
                                GM_ADDR y, const ClipByValueTilingData* tilingData);
    __aicore__ inline void Process();

private:
    __aicore__ inline void CopyIn(int64_t progress, int64_t currentNum);
    __aicore__ inline void CopyOut(int64_t progress, int64_t currentNum);
    __aicore__ inline void Compute(int64_t currentNum);

private:
    TPipe pipe;

    TQue<QuePosition::VECIN,  BUFFER_NUM> inputQueueX;
    TQue<QuePosition::VECIN,  BUFFER_NUM> inputQueueMin;
    TQue<QuePosition::VECIN,  BUFFER_NUM> inputQueueMax;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outputQueueY;

    GlobalTensor<T> inputGMX;
    GlobalTensor<T> inputGMMin;
    GlobalTensor<T> inputGMMax;
    GlobalTensor<T> outputGMY;

    int64_t blockOffset_ = 0;   // 当前核在全局 tensor 上的起始元素偏移
    int64_t blockLength_ = 0;   // 当前核负责处理的元素总数
    int64_t ubLength_    = 0;   // 单次 UB 循环处理元素数
};

template <typename T>
__aicore__ inline void ClipByValue<T>::Init(GM_ADDR x, GM_ADDR clip_value_min, GM_ADDR clip_value_max,
                                            GM_ADDR y, const ClipByValueTilingData* tilingData)
{
    const int64_t blockIdx    = GetBlockIdx();
    const int64_t totalNum    = tilingData->totalNum;
    const int64_t blockFactor = tilingData->blockFactor;
    ubLength_ = tilingData->ubFactor;

    blockOffset_ = blockIdx * blockFactor;
    if (blockOffset_ >= totalNum) {
        blockLength_ = 0;
    } else if (blockOffset_ + blockFactor <= totalNum) {
        blockLength_ = blockFactor;
    } else {
        blockLength_ = totalNum - blockOffset_;
    }
    if (blockLength_ <= 0) {
        return;
    }

    inputGMX .SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x),              totalNum);
    inputGMMin.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(clip_value_min), totalNum);
    inputGMMax.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(clip_value_max), totalNum);
    outputGMY.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(y),              totalNum);

    // 每条 queue 的深度为 BUFFER_NUM，每块可容纳 ubLength_ 个元素
    const uint32_t bufferBytes = static_cast<uint32_t>(ubLength_ * sizeof(T));
    pipe.InitBuffer(inputQueueX,   BUFFER_NUM, bufferBytes);
    pipe.InitBuffer(inputQueueMin, BUFFER_NUM, bufferBytes);
    pipe.InitBuffer(inputQueueMax, BUFFER_NUM, bufferBytes);
    pipe.InitBuffer(outputQueueY,  BUFFER_NUM, bufferBytes);
}

template <typename T>
__aicore__ inline void ClipByValue<T>::CopyIn(int64_t progress, int64_t currentNum)
{
    const int64_t gOffset = blockOffset_ + progress * ubLength_;
    const uint32_t copyBytes = static_cast<uint32_t>(currentNum * sizeof(T));

    LocalTensor<T> xLocal   = inputQueueX  .AllocTensor<T>();
    LocalTensor<T> minLocal = inputQueueMin.AllocTensor<T>();
    LocalTensor<T> maxLocal = inputQueueMax.AllocTensor<T>();

    DataCopyExtParams copyParams{1, copyBytes, 0, 0, 0};
    DataCopyPadExtParams<T> padParams{false, 0, 0, static_cast<T>(0)};

    DataCopyPad(xLocal,   inputGMX  [gOffset], copyParams, padParams);
    DataCopyPad(minLocal, inputGMMin[gOffset], copyParams, padParams);
    DataCopyPad(maxLocal, inputGMMax[gOffset], copyParams, padParams);

    inputQueueX  .EnQue(xLocal);
    inputQueueMin.EnQue(minLocal);
    inputQueueMax.EnQue(maxLocal);
}

template <typename T>
__aicore__ inline void ClipByValue<T>::Compute(int64_t currentNum)
{
    LocalTensor<T> xLocal   = inputQueueX  .DeQue<T>();
    LocalTensor<T> minLocal = inputQueueMin.DeQue<T>();
    LocalTensor<T> maxLocal = inputQueueMax.DeQue<T>();
    LocalTensor<T> yLocal   = outputQueueY .AllocTensor<T>();

    // y = max(min(x, clip_max), clip_min)
    Min(yLocal, xLocal, maxLocal, static_cast<uint32_t>(currentNum));
    Max(yLocal, yLocal, minLocal, static_cast<uint32_t>(currentNum));

    outputQueueY.EnQue(yLocal);

    inputQueueX  .FreeTensor(xLocal);
    inputQueueMin.FreeTensor(minLocal);
    inputQueueMax.FreeTensor(maxLocal);
}

template <typename T>
__aicore__ inline void ClipByValue<T>::CopyOut(int64_t progress, int64_t currentNum)
{
    LocalTensor<T> yLocal = outputQueueY.DeQue<T>();
    const int64_t gOffset = blockOffset_ + progress * ubLength_;
    const uint32_t copyBytes = static_cast<uint32_t>(currentNum * sizeof(T));

    DataCopyExtParams copyParams{1, copyBytes, 0, 0, 0};
    DataCopyPad(outputGMY[gOffset], yLocal, copyParams);

    outputQueueY.FreeTensor(yLocal);
}

template <typename T>
__aicore__ inline void ClipByValue<T>::Process()
{
    if (blockLength_ <= 0) {
        return;
    }
    for (int64_t i = 0; i < blockLength_; i += ubLength_) {
        const int64_t currentNum =
            (blockLength_ - i < ubLength_) ? (blockLength_ - i) : ubLength_;
        const int64_t progress = i / ubLength_;
        CopyIn(progress, currentNum);
        Compute(currentNum);
        CopyOut(progress, currentNum);
    }
}

} // namespace NsClipByValue
#endif // CLIPBYVALUE_H