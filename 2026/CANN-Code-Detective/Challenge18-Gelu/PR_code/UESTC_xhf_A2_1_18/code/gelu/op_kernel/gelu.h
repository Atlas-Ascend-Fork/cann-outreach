/*!
 * \file gelu.h
 * \brief Gelu 算子 kernel 类定义
 */

#ifndef GELU_H
#define GELU_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "gelu_tiling_data.h"
#include "gelu_tiling_key.h"

namespace NsGelu {

using namespace AscendC;

constexpr int32_t BUFFER_NUM = 2;
constexpr float GELU_CUBIC = 0.044715f;
constexpr float GELU_SCALE = 0.7978845608028654f;

template <typename T>
class Gelu {
public:
    __aicore__ inline Gelu(){};

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, const GeluTilingData* tilingData);
    __aicore__ inline void Process();

private:
    __aicore__ inline void CopyIn(int64_t progress, int64_t currentNum);
    __aicore__ inline void CopyOut(int64_t progress, int64_t currentNum);
    __aicore__ inline void Compute(int64_t currentNum);

private:
    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueueX;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outputQueueY;
    TBuf<QuePosition::VECCALC> firstBuffer;
    TBuf<QuePosition::VECCALC> secondBuffer;

    GlobalTensor<T> inputGMX;
    GlobalTensor<T> outputGMY;

    int64_t blockLength_ = 0;
    int64_t ubLength_ = 0;
};

template <typename T>
__aicore__ inline void Gelu<T>::Init(GM_ADDR x, GM_ADDR y, const GeluTilingData* tilingData)
{
    const int64_t start = static_cast<int64_t>(GetBlockIdx()) * tilingData->blockFactor;
    if (start >= tilingData->totalNum) {
        return;
    }
    const int64_t remaining = tilingData->totalNum - start;
    blockLength_ = remaining < tilingData->blockFactor ? remaining : tilingData->blockFactor;
    ubLength_ = tilingData->ubFactor;
    inputGMX.SetGlobalBuffer((__gm__ T*)x + start, blockLength_);
    outputGMY.SetGlobalBuffer((__gm__ T*)y + start, blockLength_);
    pipe.InitBuffer(inputQueueX, BUFFER_NUM, ubLength_ * sizeof(T));
    pipe.InitBuffer(outputQueueY, BUFFER_NUM, ubLength_ * sizeof(T));
    pipe.InitBuffer(firstBuffer, ubLength_ * sizeof(float));
    pipe.InitBuffer(secondBuffer, ubLength_ * sizeof(float));
}

template <typename T>
__aicore__ inline void Gelu<T>::CopyIn(int64_t progress, int64_t currentNum)
{
    auto xLocal = inputQueueX.AllocTensor<T>();
    DataCopy(xLocal, inputGMX[progress], currentNum);
    inputQueueX.EnQue(xLocal);
}

template <typename T>
__aicore__ inline void Gelu<T>::Compute(int64_t currentNum)
{
    auto xLocal = inputQueueX.DeQue<T>();
    auto yLocal = outputQueueY.AllocTensor<T>();
    auto a = firstBuffer.Get<float>();
    auto b = secondBuffer.Get<float>();
    const uint32_t n = static_cast<uint32_t>(currentNum);

    // The polynomial and Tanh are evaluated in float32 for both input types.
    if constexpr (sizeof(T) == sizeof(half)) {
        Cast(a, xLocal, RoundMode::CAST_NONE, n);
    } else {
        Muls(a, xLocal, 1.0f, n);
    }
    PipeBarrier<PIPE_V>();
    // x + c*x^3 = x*(1+c*x^2). Scalar vector instructions avoid a third working tensor.
    Mul(b, a, a, n);
    PipeBarrier<PIPE_V>();
    Muls(b, b, GELU_CUBIC, n);
    PipeBarrier<PIPE_V>();
    Adds(b, b, 1.0f, n);
    PipeBarrier<PIPE_V>();
    Mul(b, b, a, n);
    PipeBarrier<PIPE_V>();
    Muls(b, b, GELU_SCALE, n);
    PipeBarrier<PIPE_V>();
    Tanh(a, b, n);
    PipeBarrier<PIPE_V>();
    Adds(a, a, 1.0f, n);
    PipeBarrier<PIPE_V>();
    Muls(a, a, 0.5f, n);
    PipeBarrier<PIPE_V>();

    if constexpr (sizeof(T) == sizeof(half)) {
        // The polynomial is no longer needed; reuse b as the float32 input.
        Cast(b, xLocal, RoundMode::CAST_NONE, n);
        PipeBarrier<PIPE_V>();
        Mul(a, a, b, n);
        PipeBarrier<PIPE_V>();
        Cast(yLocal, a, RoundMode::CAST_RINT, n);
    } else {
        Mul(yLocal, a, xLocal, n);
    }
    outputQueueY.EnQue(yLocal);
    inputQueueX.FreeTensor(xLocal);
}

template <typename T>
__aicore__ inline void Gelu<T>::CopyOut(int64_t progress, int64_t currentNum)
{
    auto yLocal = outputQueueY.DeQue<T>();
    DataCopy(outputGMY[progress], yLocal, currentNum);
    outputQueueY.FreeTensor(yLocal);
}

template <typename T>
__aicore__ inline void Gelu<T>::Process()
{
    // Host aligns the block and tile lengths, including the final remainder.
    for (int64_t offset = 0; ubLength_ > 0 && offset < blockLength_; offset += ubLength_) {
        const int64_t remaining = blockLength_ - offset;
        const int64_t count = remaining < ubLength_ ? remaining : ubLength_;
        CopyIn(offset, count);
        Compute(count);
        CopyOut(offset, count);
    }
}

} // namespace NsGelu
#endif // GELU_H
