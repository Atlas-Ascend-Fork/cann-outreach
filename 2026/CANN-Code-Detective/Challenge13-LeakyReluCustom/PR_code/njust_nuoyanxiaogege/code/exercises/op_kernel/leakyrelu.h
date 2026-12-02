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

constexpr int32_t BUFFER_NUM = 1;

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
    TBuf<TPosition::VECCALC> workBuffer;
    TBuf<TPosition::VECCALC> scalarBuffer;
    TBuf<TPosition::VECCALC> positiveBuffer;
    TBuf<TPosition::VECCALC> negativeBuffer;

    GlobalTensor<T> inputGMX;
    GlobalTensor<T> outputGMY;

    int64_t blockLength_ = 0;
    int64_t ubLength_ = 0;
    float negativeSlope_ = 0.0f;
};

template <typename T>
__aicore__ inline void Leakyrelu<T>::Init(GM_ADDR x, GM_ADDR y, const LeakyreluTilingData* tilingData)
{
    const int64_t offset = tilingData->blockFactor * GetBlockIdx();
    ubLength_ = tilingData->ubFactor;
    if (offset >= tilingData->totalNum || ubLength_ <= 0) {
        return;
    }
    const int64_t remaining = tilingData->totalNum - offset;
    blockLength_ = remaining < tilingData->blockFactor ? remaining : tilingData->blockFactor;
    negativeSlope_ = tilingData->negativeSlope;
    inputGMX.SetGlobalBuffer((__gm__ T*)x + offset, blockLength_);
    outputGMY.SetGlobalBuffer((__gm__ T*)y + offset, blockLength_);
    pipe.InitBuffer(inputQueueX, BUFFER_NUM, ubLength_ * sizeof(T));
    pipe.InitBuffer(outputQueueY, BUFFER_NUM, ubLength_ * sizeof(T));
    pipe.InitBuffer(workBuffer, ubLength_ * sizeof(float));
    pipe.InitBuffer(scalarBuffer, ubLength_ * sizeof(float));
    pipe.InitBuffer(positiveBuffer, ubLength_ * sizeof(float));
    pipe.InitBuffer(negativeBuffer, ubLength_ * sizeof(float));
}

template <typename T>
__aicore__ inline void Leakyrelu<T>::CopyIn(int64_t progress, int64_t currentNum)
{
    auto xLocal = inputQueueX.AllocTensor<T>();
    const uint32_t bytes = currentNum * sizeof(T);
    if (bytes % 32 == 0) {
        DataCopy(xLocal, inputGMX[progress], currentNum);
    } else {
        const DataCopyExtParams copy{1, bytes, 0, 0, 0};
        const DataCopyPadExtParams<T> pad{true, 0, 0, 0};
        DataCopyPad(xLocal, inputGMX[progress], copy, pad);
    }
    inputQueueX.EnQue(xLocal);
}

template <typename T>
__aicore__ inline void Leakyrelu<T>::Compute(int64_t currentNum)
{
    auto xLocal = inputQueueX.DeQue<T>();
    auto yLocal = outputQueueY.AllocTensor<T>();
    auto work = workBuffer.Get<float>();
    auto scalar = scalarBuffer.Get<float>();
    auto positive = positiveBuffer.Get<float>();
    auto negative = negativeBuffer.Get<float>();
    auto value = work;
    if constexpr (sizeof(T) == sizeof(float)) {
        value = xLocal;
    } else {
        Cast(work, xLocal, RoundMode::CAST_NONE, currentNum);
    }

    Duplicate(scalar, 0.0f, currentNum);
    PipeBarrier<PIPE_V>();
    Max(positive, value, scalar, currentNum);
    Min(negative, value, scalar, currentNum);
    PipeBarrier<PIPE_V>();
    Duplicate(scalar, negativeSlope_, currentNum);
    PipeBarrier<PIPE_V>();
    Mul(work, negative, scalar, currentNum);
    PipeBarrier<PIPE_V>();
    if constexpr (sizeof(T) == sizeof(float)) {
        Add(yLocal, positive, work, currentNum);
    } else {
        Add(negative, positive, work, currentNum);
        PipeBarrier<PIPE_V>();
        Cast(yLocal, negative, RoundMode::CAST_RINT, currentNum);
    }
    outputQueueY.EnQue(yLocal);
    inputQueueX.FreeTensor(xLocal);
}

template <typename T>
__aicore__ inline void Leakyrelu<T>::CopyOut(int64_t progress, int64_t currentNum)
{
    auto yLocal = outputQueueY.DeQue<T>();
    const uint32_t bytes = currentNum * sizeof(T);
    if (bytes % 32 == 0) {
        DataCopy(outputGMY[progress], yLocal, currentNum);
    } else {
        const DataCopyExtParams copy{1, bytes, 0, 0, 0};
        DataCopyPad(outputGMY[progress], yLocal, copy);
    }
    outputQueueY.FreeTensor(yLocal);
}

template <typename T>
__aicore__ inline void Leakyrelu<T>::Process()
{
    for (int64_t offset = 0; offset < blockLength_;) {
        const int64_t remaining = blockLength_ - offset;
        const int64_t count = remaining < ubLength_ ? remaining : ubLength_;
        CopyIn(offset, count);
        Compute(count);
        CopyOut(offset, count);
        offset += count;
    }
}

} // namespace NsLeakyrelu
#endif // LEAKYRELU_H
