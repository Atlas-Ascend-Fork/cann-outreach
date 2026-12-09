/*!
 * \file tanh.h
 * \brief Tanh 算子 kernel 类定义
 */

#ifndef TANH_H
#define TANH_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "tanh_tiling_data.h"
#include "tanh_tiling_key.h"

namespace NsTanh {

using namespace AscendC;

constexpr int32_t BUFFER_NUM = 2;

template <typename T>
class Tanh {
public:
    __aicore__ inline Tanh(){};

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, const TanhTilingData* tilingData);
    __aicore__ inline void Process();

private:
    __aicore__ inline void CopyIn(int64_t progress, int64_t currentNum);
    __aicore__ inline void CopyOut(int64_t progress, int64_t currentNum);
    __aicore__ inline void Compute(int64_t currentNum);

private:
    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueueX;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outputQueueY;

    TBuf<QuePosition::VECCALC> valueBuffer;
    TBuf<QuePosition::VECCALC> numeratorBuffer;

    GlobalTensor<T> inputGMX;
    GlobalTensor<T> outputGMY;

    int64_t blockLength_ = 0;
    int64_t ubLength_ = 0;
};

template <typename T>
__aicore__ inline void Tanh<T>::Init(GM_ADDR x, GM_ADDR y, const TanhTilingData* tilingData)
{
    const int64_t offset = GetBlockIdx() * tilingData->blockFactor;
    const int64_t remaining = tilingData->totalNum - offset;
    if (remaining <= 0) {
        return;
    }
    blockLength_ = remaining < tilingData->blockFactor ? remaining : tilingData->blockFactor;
    ubLength_ = tilingData->ubFactor;
    inputGMX.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x) + offset, blockLength_);
    outputGMY.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(y) + offset, blockLength_);
    pipe.InitBuffer(inputQueueX, BUFFER_NUM, ubLength_ * sizeof(T));
    pipe.InitBuffer(outputQueueY, BUFFER_NUM, ubLength_ * sizeof(T));
    pipe.InitBuffer(valueBuffer, ubLength_ * sizeof(float));
    pipe.InitBuffer(numeratorBuffer, ubLength_ * sizeof(float));
}

template <typename T>
__aicore__ inline void Tanh<T>::CopyIn(int64_t progress, int64_t currentNum)
{
    LocalTensor<T> input = inputQueueX.AllocTensor<T>();
    const DataCopyExtParams copy{1, static_cast<uint32_t>(currentNum * sizeof(T)), 0, 0, 0};
    const DataCopyPadExtParams<T> pad{false, 0, 0, 0};
    DataCopyPad(input, inputGMX[progress], copy, pad);
    inputQueueX.EnQue(input);
}

template <typename T>
__aicore__ inline void Tanh<T>::Compute(int64_t currentNum)
{
    LocalTensor<T> input = inputQueueX.DeQue<T>();
    LocalTensor<T> output = outputQueueY.AllocTensor<T>();
    LocalTensor<float> value = valueBuffer.Get<float>();
    LocalTensor<float> numerator = numeratorBuffer.Get<float>();
    const uint32_t count = static_cast<uint32_t>(currentNum);

    // tanh(x) = 2/(1+exp(-2x))-1. At |x| >= 10 the FP32 result saturates to ±1.
    // Evaluate in FP32 and bound the exponent to [-20, 20].
    if constexpr (sizeof(T) == sizeof(half)) {
        Cast(value, input, RoundMode::CAST_NONE, count);
        PipeBarrier<PIPE_V>();
        Maxs(value, value, -10.0f, count);
    } else {
        Maxs(value, input, -10.0f, count);
    }
    PipeBarrier<PIPE_V>();
    Mins(value, value, 10.0f, count);
    PipeBarrier<PIPE_V>();
    Muls(value, value, -2.0f, count);
    PipeBarrier<PIPE_V>();
    Exp(value, value, count);
    PipeBarrier<PIPE_V>();
    Adds(value, value, 1.0f, count);
    Duplicate(numerator, 2.0f, count);
    PipeBarrier<PIPE_V>();
    Div(numerator, numerator, value, count);
    PipeBarrier<PIPE_V>();
    if constexpr (sizeof(T) == sizeof(half)) {
        Adds(value, numerator, -1.0f, count);
        PipeBarrier<PIPE_V>();
        Cast(output, value, RoundMode::CAST_RINT, count);
    } else {
        Adds(output, numerator, -1.0f, count);
    }

    outputQueueY.EnQue(output);
    inputQueueX.FreeTensor(input);
}

template <typename T>
__aicore__ inline void Tanh<T>::CopyOut(int64_t progress, int64_t currentNum)
{
    LocalTensor<T> output = outputQueueY.DeQue<T>();
    const DataCopyExtParams copy{1, static_cast<uint32_t>(currentNum * sizeof(T)), 0, 0, 0};
    DataCopyPad(outputGMY[progress], output, copy);
    outputQueueY.FreeTensor(output);
}

template <typename T>
__aicore__ inline void Tanh<T>::Process()
{
    for (int64_t offset = 0; offset < blockLength_; offset += ubLength_) {
        const int64_t remaining = blockLength_ - offset;
        const int64_t count = remaining < ubLength_ ? remaining : ubLength_;
        CopyIn(offset, count);
        Compute(count);
        CopyOut(offset, count);
    }
}

} // namespace NsTanh
#endif // TANH_H
