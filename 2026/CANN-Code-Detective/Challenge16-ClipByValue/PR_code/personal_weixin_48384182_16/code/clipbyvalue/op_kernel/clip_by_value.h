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
    __aicore__ inline void CopyIn(int64_t start, int64_t currentNum);
    __aicore__ inline void CopyOut(int64_t start, int64_t currentNum);
    __aicore__ inline void Compute(int64_t currentNum);
    __aicore__ inline int32_t AlignUp(int32_t num, int32_t align);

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

    int64_t totalNum_ = 0;
    int64_t blockLength_ = 0;
    int64_t ubLength_ = 0;
    int32_t alignElem_ = 0;
};

template <typename T>
__aicore__ inline void ClipByValue<T>::Init(GM_ADDR x, GM_ADDR clip_value_min, GM_ADDR clip_value_max, GM_ADDR y, const ClipByValueTilingData* tilingData)
{
    totalNum_ = tilingData->totalNum;
    blockLength_ = tilingData->blockFactor;
    ubLength_ = tilingData->ubFactor;
    alignElem_ = 32 / sizeof(T);

    inputGMX.SetGlobalBuffer((__gm__ T*)x, totalNum_);
    inputGMMin.SetGlobalBuffer((__gm__ T*)clip_value_min, totalNum_);
    inputGMMax.SetGlobalBuffer((__gm__ T*)clip_value_max, totalNum_);
    outputGMY.SetGlobalBuffer((__gm__ T*)y, totalNum_);

    pipe.InitBuffer(inputQueueX, BUFFER_NUM, ubLength_ * sizeof(T));
    pipe.InitBuffer(inputQueueMin, BUFFER_NUM, ubLength_ * sizeof(T));
    pipe.InitBuffer(inputQueueMax, BUFFER_NUM, ubLength_ * sizeof(T));
    pipe.InitBuffer(outputQueueY, BUFFER_NUM, ubLength_ * sizeof(T));
}

template <typename T>
__aicore__ inline int32_t ClipByValue<T>::AlignUp(int32_t num, int32_t align)
{
    return ((num + align - 1) / align) * align;
}

template <typename T>
__aicore__ inline void ClipByValue<T>::CopyIn(int64_t start, int64_t currentNum)
{
    LocalTensor<T> xLocal = inputQueueX.AllocTensor<T>();
    LocalTensor<T> minLocal = inputQueueMin.AllocTensor<T>();
    LocalTensor<T> maxLocal = inputQueueMax.AllocTensor<T>();
    int32_t realElem = (int32_t)currentNum;
    int32_t alignElem = AlignUp(realElem, alignElem_);
    if (realElem == alignElem) {
        DataCopy(xLocal, inputGMX[start], realElem);
        DataCopy(minLocal, inputGMMin[start], realElem);
        DataCopy(maxLocal, inputGMMax[start], realElem);
    } else {
        DataCopyExtParams copyParams{1, (uint32_t)(realElem * sizeof(T)), 0, 0, 0};
        DataCopyPadExtParams<T> padParams{true, 0, (uint8_t)(alignElem - realElem), 0};
        DataCopyPad(xLocal, inputGMX[start], copyParams, padParams);
        DataCopyPad(minLocal, inputGMMin[start], copyParams, padParams);
        DataCopyPad(maxLocal, inputGMMax[start], copyParams, padParams);
    }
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

    int32_t alignElem = AlignUp((int32_t)currentNum, alignElem_);
    Max(yLocal, xLocal, minLocal, alignElem);
    Min(yLocal, yLocal, maxLocal, alignElem);

    outputQueueY.EnQue(yLocal);
    inputQueueX.FreeTensor(xLocal);
    inputQueueMin.FreeTensor(minLocal);
    inputQueueMax.FreeTensor(maxLocal);
}

template <typename T>
__aicore__ inline void ClipByValue<T>::CopyOut(int64_t start, int64_t currentNum)
{
    LocalTensor<T> yLocal = outputQueueY.DeQue<T>();
    int32_t realElem = (int32_t)currentNum;
    int32_t alignElem = AlignUp(realElem, alignElem_);
    if (realElem == alignElem) {
        DataCopy(outputGMY[start], yLocal, realElem);
    } else {
        DataCopyExtParams copyParams{1, (uint32_t)(realElem * sizeof(T)), 0, 0, 0};
        DataCopyPad(outputGMY[start], yLocal, copyParams);
    }
    outputQueueY.FreeTensor(yLocal);
}

template <typename T>
__aicore__ inline void ClipByValue<T>::Process()
{
    if (blockLength_ <= 0) {
        return;
    }
    int64_t blockStart = GetBlockIdx() * blockLength_;
    if (blockStart >= totalNum_) {
        return;
    }
    int64_t blockCount = (totalNum_ - blockStart) < blockLength_ ? (totalNum_ - blockStart) : blockLength_;
    int64_t loopCount = (blockCount + ubLength_ - 1) / ubLength_;
    for (int64_t i = 0; i < loopCount; i++) {
        int64_t currentNum = (blockCount - i * ubLength_) > ubLength_ ? ubLength_ : (blockCount - i * ubLength_);
        CopyIn(blockStart + i * ubLength_, currentNum);
        Compute(currentNum);
        CopyOut(blockStart + i * ubLength_, currentNum);
    }
}

} // namespace NsClipByValue
#endif // CLIPBYVALUE_H