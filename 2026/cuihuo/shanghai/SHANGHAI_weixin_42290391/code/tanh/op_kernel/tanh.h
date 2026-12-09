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
constexpr uint32_t DMA_BLOCK_BYTES = 32;
constexpr uint32_t VECTOR_REPEAT_BYTES = 256;

template <typename T>
class Tanh {
public:
    __aicore__ inline Tanh(){};

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, const TanhTilingData* tilingData);
    __aicore__ inline void Process();

private:
    __aicore__ inline void CopyIn(int64_t offset, uint32_t count);
    __aicore__ inline void CopyOut(int64_t offset, uint32_t count);
    __aicore__ inline void Compute(uint32_t count);

private:
    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueueX;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outputQueueY;
    TBuf<QuePosition::VECCALC> scratch;

    GlobalTensor<T> inputGMX;
    GlobalTensor<T> outputGMY;

    int64_t blockLength_ = 0;
    uint32_t ubLength_ = 0;
};

template <typename T>
__aicore__ inline void Tanh<T>::Init(GM_ADDR x, GM_ADDR y, const TanhTilingData* tilingData)
{
    const int64_t offset = static_cast<int64_t>(GetBlockIdx()) * tilingData->blockFactor;
    if (offset >= tilingData->totalNum) {
        return;
    }
    const int64_t remaining = tilingData->totalNum - offset;
    blockLength_ = remaining < tilingData->blockFactor ? remaining : tilingData->blockFactor;
    ubLength_ = static_cast<uint32_t>(tilingData->ubFactor);
    inputGMX.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x) + offset, blockLength_);
    outputGMY.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(y) + offset, blockLength_);

    const int32_t bufferCount = blockLength_ > ubLength_ ? BUFFER_NUM : 1;
    pipe.InitBuffer(inputQueueX, bufferCount, ubLength_ * sizeof(T));
    pipe.InitBuffer(outputQueueY, bufferCount, ubLength_ * sizeof(T));
    constexpr uint32_t scratchBytes = sizeof(T) == sizeof(half) ? 2 * sizeof(float) : sizeof(float);
    pipe.InitBuffer(scratch, ubLength_ * scratchBytes);
}

template <typename T>
__aicore__ inline void Tanh<T>::CopyIn(int64_t offset, uint32_t count)
{
    LocalTensor<T> input = inputQueueX.template AllocTensor<T>();
    const uint32_t bytes = count * sizeof(T);
    if (bytes % DMA_BLOCK_BYTES == 0) {
        DataCopy(input, inputGMX[offset], count);
    } else {
        const DataCopyExtParams copy{1, bytes, 0, 0, 0};
        const DataCopyPadExtParams<T> pad{true, 0, 0, 0};
        DataCopyPad(input, inputGMX[offset], copy, pad);
    }
    inputQueueX.EnQue(input);
}

template <typename T>
__aicore__ inline void Tanh<T>::Compute(uint32_t count)
{
    LocalTensor<T> input = inputQueueX.template DeQue<T>();
    LocalTensor<T> output = outputQueueY.template AllocTensor<T>();
    LocalTensor<float> exponent = scratch.Get<float>();
    LocalTensor<float> magnitude;
    if constexpr (sizeof(T) == sizeof(half)) {
        magnitude = exponent[ubLength_];
        Cast(magnitude, input, RoundMode::CAST_NONE, count);
        PipeBarrier<PIPE_V>();
        Abs(exponent, magnitude, count);
    } else {
        magnitude = output;
        Abs(exponent, input, count);
    }
    // e = exp(-2 * abs(x)) stays in [0, 1], including for infinite inputs.
    PipeBarrier<PIPE_V>();
    Muls(exponent, exponent, -2.0f, count);
    PipeBarrier<PIPE_V>();
    Exp(exponent, exponent, count);
    PipeBarrier<PIPE_V>();
    Muls(magnitude, exponent, -1.0f, count);
    PipeBarrier<PIPE_V>();
    Adds(magnitude, magnitude, 1.0f, count);
    Adds(exponent, exponent, 1.0f, count);
    PipeBarrier<PIPE_V>();
    Div(magnitude, magnitude, exponent, count);
    PipeBarrier<PIPE_V>();

    // Copy the input sign bit onto (1 - e) / (1 + e), including for -0.
    if constexpr (sizeof(T) == sizeof(half)) {
        Cast(output, magnitude, RoundMode::CAST_RINT, count);
        Duplicate(exponent.ReinterpretCast<uint16_t>(), static_cast<uint16_t>(0x8000), count);
    } else {
        Duplicate(exponent.ReinterpretCast<uint32_t>(), 0x80000000U, count);
    }
    auto sign = exponent.ReinterpretCast<uint16_t>();
    auto outputBits = output.template ReinterpretCast<uint16_t>();
    const uint32_t lanes = count * sizeof(T) / sizeof(uint16_t);
    PipeBarrier<PIPE_V>();
    And(sign, input.template ReinterpretCast<uint16_t>(), sign, lanes);
    PipeBarrier<PIPE_V>();
    Or(outputBits, outputBits, sign, lanes);
    if constexpr (sizeof(T) == sizeof(half)) {
        // FP32-to-FP16 conversion may lose NaNs. Keep the input bits in those lanes.
        auto validMask = exponent.ReinterpretCast<uint8_t>();
        constexpr uint32_t repeatElements = VECTOR_REPEAT_BYTES / sizeof(half);
        const uint32_t compareCount = (count + repeatElements - 1) / repeatElements * repeatElements;
        PipeBarrier<PIPE_V>();
        Compare(validMask, input, input, CMPMODE::EQ, compareCount);
        PipeBarrier<PIPE_V>();
        Select(output, validMask, output, input, SELMODE::VSEL_TENSOR_TENSOR_MODE, count);
    }
    outputQueueY.EnQue(output);
    inputQueueX.FreeTensor(input);
}

template <typename T>
__aicore__ inline void Tanh<T>::CopyOut(int64_t offset, uint32_t count)
{
    LocalTensor<T> output = outputQueueY.template DeQue<T>();
    const uint32_t bytes = count * sizeof(T);
    if (bytes % DMA_BLOCK_BYTES == 0) {
        DataCopy(outputGMY[offset], output, count);
    } else {
        const DataCopyExtParams copy{1, bytes, 0, 0, 0};
        DataCopyPad(outputGMY[offset], output, copy);
    }
    outputQueueY.FreeTensor(output);
}

template <typename T>
__aicore__ inline void Tanh<T>::Process()
{
    if (blockLength_ == 0) {
        return;
    }
    uint32_t count = blockLength_ < ubLength_ ? static_cast<uint32_t>(blockLength_) : ubLength_;
    CopyIn(0, count);
    for (int64_t offset = 0; offset < blockLength_; offset += ubLength_) {
        const int64_t remaining = blockLength_ - offset - count;
        const uint32_t nextCount = remaining < ubLength_ ? static_cast<uint32_t>(remaining) : ubLength_;
        if (nextCount != 0) {
            CopyIn(offset + ubLength_, nextCount);
        }
        Compute(count);
        CopyOut(offset, count);
        count = nextCount;
    }
}

} // namespace NsTanh
#endif // TANH_H
