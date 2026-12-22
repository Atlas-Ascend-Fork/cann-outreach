/*!
 * \file gelu.h
 * \brief Gaussian error linear unit with the tanh approximation.
 */
#ifndef GELU_H
#define GELU_H

#include "kernel_operator.h"
#if __has_include("math/tanh.h")
#include "math/tanh.h"
#elif __has_include("lib/math/tanh.h")
#include "lib/math/tanh.h"
#elif __has_include("activation/tanh.h")
#include "activation/tanh.h"
#elif __has_include("lib/activation/tanh.h")
#include "lib/activation/tanh.h"
#elif __has_include("lib/mathlib.h")
#include "lib/mathlib.h"
#endif
#include "kernel_tiling/kernel_tiling.h"
#include "gelu_tiling_data.h"
#include "gelu_tiling_key.h"

namespace NsGelu {
using namespace AscendC;

constexpr int32_t BUFFER_NUM = 2;
constexpr float GELU_COEFF = 0.044715f;
constexpr float GELU_SCALE = 0.7978845608f;

template <typename T>
class Gelu {
public:
    __aicore__ inline Gelu() = default;
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, const GeluTilingData* tilingData);
    __aicore__ inline void Process();

private:
    __aicore__ inline void CopyIn(int64_t offset, int64_t count);
    __aicore__ inline void Compute(int64_t count);
    __aicore__ inline void CopyOut(int64_t offset, int64_t count);

    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueueX;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outputQueueY;
    TBuf<QuePosition::VECCALC> workBuffer;
    TBuf<QuePosition::VECCALC> constantBuffer;
    GlobalTensor<T> inputGMX;
    GlobalTensor<T> outputGMY;
    int64_t blockLength_ = 0;
    int64_t ubLength_ = 0;
};

template <typename T>
__aicore__ inline void Gelu<T>::Init(GM_ADDR x, GM_ADDR y, const GeluTilingData* tilingData)
{
    const int64_t start = static_cast<int64_t>(GetBlockIdx()) * tilingData->blockFactor;
    if (start >= tilingData->totalNum || tilingData->ubFactor <= 0) {
        return;
    }
    const int64_t remaining = tilingData->totalNum - start;
    blockLength_ = remaining < tilingData->blockFactor ? remaining : tilingData->blockFactor;
    ubLength_ = tilingData->ubFactor;
    inputGMX.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x) + start, blockLength_);
    outputGMY.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(y) + start, blockLength_);
    pipe.InitBuffer(inputQueueX, BUFFER_NUM, ubLength_ * sizeof(T));
    pipe.InitBuffer(outputQueueY, BUFFER_NUM, ubLength_ * sizeof(T));
    // Half inputs require separate float input and output work regions.
    constexpr int32_t workRegions = sizeof(T) == sizeof(float) ? 1 : 3;
    pipe.InitBuffer(workBuffer, workRegions * ubLength_ * sizeof(float));
    pipe.InitBuffer(constantBuffer, ubLength_ * sizeof(float));
}

template <typename T>
__aicore__ inline void Gelu<T>::CopyIn(int64_t offset, int64_t count)
{
    LocalTensor<T> input = inputQueueX.AllocTensor<T>();
    const uint32_t bytes = static_cast<uint32_t>(count * sizeof(T));
    if (bytes % 32U == 0) {
        DataCopy(input, inputGMX[offset], count);
    } else {
        const DataCopyExtParams transfer{1, bytes, 0, 0, 0};
        const DataCopyPadExtParams<T> padding{true, 0, 0, 0};
        DataCopyPad(input, inputGMX[offset], transfer, padding);
    }
    inputQueueX.EnQue(input);
}

template <typename T>
__aicore__ inline void Gelu<T>::Compute(int64_t count)
{
    LocalTensor<T> input = inputQueueX.DeQue<T>();
    LocalTensor<T> output = outputQueueY.AllocTensor<T>();
    constexpr uint32_t alignment = 32U / sizeof(T);
    const uint32_t elements = (static_cast<uint32_t>(count) + alignment - 1) / alignment * alignment;
    LocalTensor<float> poly = workBuffer.Get<float>();
    LocalTensor<float> constant = constantBuffer.Get<float>();
    LocalTensor<float> x;
    LocalTensor<float> y;
    if constexpr (sizeof(T) == sizeof(float)) {
        x = input;
        y = output;
    } else {
        x = poly[ubLength_];
        y = poly[2 * ubLength_];
        Cast(x, input, RoundMode::CAST_NONE, elements);
        PipeBarrier<PIPE_V>();
    }

    // Expand x^3 and successively reuse the constant vector for the four scalars.
    Mul(poly, x, x, elements);
    PipeBarrier<PIPE_V>();
    Mul(poly, poly, x, elements);
    PipeBarrier<PIPE_V>();
    Duplicate(constant, GELU_COEFF, elements);
    PipeBarrier<PIPE_V>();
    Mul(poly, poly, constant, elements);
    PipeBarrier<PIPE_V>();
    Add(poly, poly, x, elements);
    PipeBarrier<PIPE_V>();
    Duplicate(constant, GELU_SCALE, elements);
    PipeBarrier<PIPE_V>();
    Mul(poly, poly, constant, elements);
    PipeBarrier<PIPE_V>();
    // Tanh requires disjoint source and destination tensors.
    Tanh<float, false>(y, poly, elements);
    PipeBarrier<PIPE_V>();
    Duplicate(constant, 1.0f, elements);
    PipeBarrier<PIPE_V>();
    Add(y, y, constant, elements);
    PipeBarrier<PIPE_V>();
    Mul(y, y, x, elements);
    PipeBarrier<PIPE_V>();
    Duplicate(constant, 0.5f, elements);
    PipeBarrier<PIPE_V>();
    Mul(y, y, constant, elements);
    PipeBarrier<PIPE_V>();

    if constexpr (sizeof(T) != sizeof(float)) {
        Cast(output, y, RoundMode::CAST_RINT, elements);
    }
    outputQueueY.EnQue(output);
    inputQueueX.FreeTensor(input);
}

template <typename T>
__aicore__ inline void Gelu<T>::CopyOut(int64_t offset, int64_t count)
{
    LocalTensor<T> output = outputQueueY.DeQue<T>();
    const uint32_t bytes = static_cast<uint32_t>(count * sizeof(T));
    if (bytes % 32U == 0) {
        DataCopy(outputGMY[offset], output, count);
    } else {
        const DataCopyExtParams transfer{1, bytes, 0, 0, 0};
        DataCopyPad(outputGMY[offset], output, transfer);
    }
    outputQueueY.FreeTensor(output);
}

template <typename T>
__aicore__ inline void Gelu<T>::Process()
{
    if (blockLength_ == 0 || ubLength_ <= 0) {
        return;
    }
    for (int64_t offset = 0; offset < blockLength_; offset += ubLength_) {
        const int64_t remaining = blockLength_ - offset;
        const int64_t count = remaining < ubLength_ ? remaining : ubLength_;
        CopyIn(offset, count);
        Compute(count);
        CopyOut(offset, count);
    }
}
} // namespace NsGelu
#endif // GELU_H

