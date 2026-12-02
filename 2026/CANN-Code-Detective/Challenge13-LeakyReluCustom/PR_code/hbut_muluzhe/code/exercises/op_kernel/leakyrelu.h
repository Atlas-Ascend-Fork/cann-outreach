/*!
 * \file leakyrelu.h
 * \brief Leakyrelu 算子 kernel 类定义
 */

#ifndef LEAKYRELU_H
#define LEAKYRELU_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "leakyrelu_tiling_data.h"
#include "leakyrelu_tiling_key.h"

namespace NsLeakyrelu {

using namespace AscendC;

constexpr int32_t BUFFER_NUM = 2;
constexpr int64_t MIN_UB_ELEMS = 16;

template <typename T>
class Leakyrelu {
public:
    __aicore__ inline Leakyrelu(){};

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, const LeakyreluTilingData* tilingData);
    __aicore__ inline void Process();

private:
    __aicore__ inline void CopyIn(int64_t progress, int64_t currentNum);
    __aicore__ inline void CopyOut(int64_t progress, int64_t currentNum);
    __aicore__ inline void Compute(int64_t currentNum);

private:
    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueueX;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outputQueueY;
    TBuf<TPosition::VECCALC> maxBuffer_;
    TBuf<TPosition::VECCALC> minBuffer_;
    TBuf<TPosition::VECCALC> convertBuffer_;

    GlobalTensor<T> inputGMX;
    GlobalTensor<T> outputGMY;

    int64_t blockLength_ = 0;
    int64_t ubLength_ = 0;
    float negativeSlope_ = 0.0f;
};

template <typename T>
__aicore__ inline void Leakyrelu<T>::Init(GM_ADDR x, GM_ADDR y, const LeakyreluTilingData* tilingData)
{
    int64_t totalNum = tilingData->totalNum;
    int64_t blockFactor = tilingData->blockFactor;
    negativeSlope_ = tilingData->negativeSlope;
    ubLength_ = tilingData->ubFactor;
    if (ubLength_ < MIN_UB_ELEMS) {
        ubLength_ = MIN_UB_ELEMS;
    }

    int64_t start = static_cast<int64_t>(GetBlockIdx()) * blockFactor;
    if (start > totalNum) {
        start = totalNum;
    }
    blockLength_ = totalNum - start;
    if (blockLength_ > blockFactor) {
        blockLength_ = blockFactor;
    }

    inputGMX.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x) + start, blockLength_);
    outputGMY.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(y) + start, blockLength_);

    uint32_t inputBytes = static_cast<uint32_t>(ubLength_ * static_cast<int64_t>(sizeof(T)));
    uint32_t workBytes = static_cast<uint32_t>(ubLength_ * static_cast<int64_t>(sizeof(float)));
    pipe.InitBuffer(inputQueueX, BUFFER_NUM, inputBytes);
    pipe.InitBuffer(outputQueueY, BUFFER_NUM, inputBytes);
    pipe.InitBuffer(maxBuffer_, workBytes);
    pipe.InitBuffer(minBuffer_, workBytes);
    if constexpr (sizeof(T) < sizeof(float)) {
        pipe.InitBuffer(convertBuffer_, workBytes);
    }
}

template <typename T>
__aicore__ inline void Leakyrelu<T>::CopyIn(int64_t progress, int64_t currentNum)
{
    LocalTensor<T> inputLocal = inputQueueX.AllocTensor<T>();
    DataCopyExtParams copyParams{1, static_cast<uint32_t>(currentNum * static_cast<int64_t>(sizeof(T))), 0, 0, 0};
    DataCopyPadExtParams<T> padParams{false, 0, 0, 0};
    DataCopyPad(inputLocal, inputGMX[progress], copyParams, padParams);
    inputQueueX.EnQue(inputLocal);
}

template <typename T>
__aicore__ inline void Leakyrelu<T>::Compute(int64_t currentNum)
{
    LocalTensor<T> inputLocal = inputQueueX.DeQue<T>();
    LocalTensor<T> outputLocal = outputQueueY.AllocTensor<T>();
    LocalTensor<float> maxLocal = maxBuffer_.Get<float>();
    LocalTensor<float> minLocal = minBuffer_.Get<float>();
    uint32_t count = static_cast<uint32_t>(currentNum);

    if constexpr (sizeof(T) < sizeof(float)) {
        LocalTensor<float> convertLocal = convertBuffer_.Get<float>();
        Cast(convertLocal, inputLocal, RoundMode::CAST_NONE, count);
        Duplicate(maxLocal, 0.0f, count);
        Max(maxLocal, convertLocal, maxLocal, count);
        Duplicate(minLocal, 0.0f, count);
        Min(minLocal, convertLocal, minLocal, count);
        Muls(minLocal, minLocal, negativeSlope_, count);
        Add(maxLocal, maxLocal, minLocal, count);
        Cast(outputLocal, maxLocal, RoundMode::CAST_RINT, count);
    } else {
        Duplicate(maxLocal, 0.0f, count);
        Max(maxLocal, inputLocal, maxLocal, count);
        Duplicate(minLocal, 0.0f, count);
        Min(minLocal, inputLocal, minLocal, count);
        Muls(minLocal, minLocal, negativeSlope_, count);
        Add(outputLocal, maxLocal, minLocal, count);
    }

    inputQueueX.FreeTensor(inputLocal);
    outputQueueY.EnQue(outputLocal);
}

template <typename T>
__aicore__ inline void Leakyrelu<T>::CopyOut(int64_t progress, int64_t currentNum)
{
    LocalTensor<T> outputLocal = outputQueueY.DeQue<T>();
    DataCopyExtParams copyParams{1, static_cast<uint32_t>(currentNum * static_cast<int64_t>(sizeof(T))), 0, 0, 0};
    DataCopyPad(outputGMY[progress], outputLocal, copyParams);
    outputQueueY.FreeTensor(outputLocal);
}

template <typename T>
__aicore__ inline void Leakyrelu<T>::Process()
{
    if (blockLength_ <= 0) {
        return;
    }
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

} // namespace NsLeakyrelu
#endif // LEAKYRELU_H
