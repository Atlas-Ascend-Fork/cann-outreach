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

constexpr int32_t BUFFER_NUM = TANH_QUEUE_DEPTH;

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
    TBuf<TPosition::VECCALC> tempBuffer;

    GlobalTensor<T> inputGMX;
    GlobalTensor<T> outputGMY;

    int64_t blockLength_ = 0;
    int64_t ubLength_ = 0;
};

template <typename T>
__aicore__ inline void Tanh<T>::Init(GM_ADDR x, GM_ADDR y, const TanhTilingData* tilingData)
{
    const int64_t offset = static_cast<int64_t>(GetBlockIdx()) * tilingData->blockFactor;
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
    pipe.InitBuffer(tempBuffer, ubLength_ * TANH_TEMP_BYTES_PER_ELEMENT);
}

template <typename T>
__aicore__ inline void Tanh<T>::CopyIn(int64_t progress, int64_t currentNum)
{
    auto input = inputQueueX.AllocTensor<T>();
    const auto bytes = static_cast<uint32_t>(currentNum * sizeof(T));
    if (bytes % TANH_ALIGN_BYTES == 0) {
        DataCopy(input, inputGMX[progress], currentNum);
    } else {
        const DataCopyExtParams copy{1, bytes, 0, 0, 0};
        const DataCopyPadExtParams<T> padding{false, 0, 0, 0};
        DataCopyPad(input, inputGMX[progress], copy, padding);
    }
    inputQueueX.EnQue(input);
}

template <typename T>
__aicore__ inline void Tanh<T>::Compute(int64_t currentNum)
{
    auto input = inputQueueX.DeQue<T>();
    auto output = outputQueueY.AllocTensor<T>();
    auto exponential = tempBuffer.Get<float>();
    auto numerator = exponential[ubLength_];
    const auto count = static_cast<int32_t>(currentNum);

    // tanh(10) rounds to 1 in float32. Clipping before Exp keeps both
    // dtype paths in range and all intermediate arithmetic in float32.
    if constexpr (sizeof(T) == sizeof(half)) {
        Cast(exponential, input, RoundMode::CAST_NONE, count);
        PipeBarrier<PIPE_V>();
        Mins(exponential, exponential, 10.0f, count);
    } else {
        Mins(exponential, input, 10.0f, count);
    }
    PipeBarrier<PIPE_V>();
    Maxs(exponential, exponential, -10.0f, count);
    PipeBarrier<PIPE_V>();
    Muls(exponential, exponential, 2.0f, count);
    PipeBarrier<PIPE_V>();
    Exp(exponential, exponential, count);
    PipeBarrier<PIPE_V>();
    Adds(numerator, exponential, -1.0f, count);
    PipeBarrier<PIPE_V>();
    Adds(exponential, exponential, 1.0f, count);
    PipeBarrier<PIPE_V>();

    if constexpr (sizeof(T) == sizeof(half)) {
        Div(numerator, numerator, exponential, count);
        PipeBarrier<PIPE_V>();
        Cast(output, numerator, RoundMode::CAST_RINT, count);
    } else {
        Div(output, numerator, exponential, count);
    }
    outputQueueY.EnQue(output);
    inputQueueX.FreeTensor(input);
}

template <typename T>
__aicore__ inline void Tanh<T>::CopyOut(int64_t progress, int64_t currentNum)
{
    auto output = outputQueueY.DeQue<T>();
    const auto bytes = static_cast<uint32_t>(currentNum * sizeof(T));
    if (bytes % TANH_ALIGN_BYTES == 0) {
        DataCopy(outputGMY[progress], output, currentNum);
    } else {
        const DataCopyExtParams copy{1, bytes, 0, 0, 0};
        DataCopyPad(outputGMY[progress], output, copy);
    }
    outputQueueY.FreeTensor(output);
}

template <typename T>
__aicore__ inline void Tanh<T>::Process()
{
    for (int64_t offset = 0; offset < blockLength_; offset += ubLength_) {
        const int64_t remaining = blockLength_ - offset;
        const int64_t currentNum = remaining < ubLength_ ? remaining : ubLength_;
        CopyIn(offset, currentNum);
        Compute(currentNum);
        CopyOut(offset, currentNum);
    }
}

} // namespace NsTanh
#endif // TANH_H
