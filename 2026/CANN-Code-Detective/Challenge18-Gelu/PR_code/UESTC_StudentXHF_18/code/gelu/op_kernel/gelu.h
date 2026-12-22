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
constexpr uint32_t DMA_BYTES = 32;
constexpr float CUBIC_COEFF = 0.044715f;
constexpr float SQRT_TWO_OVER_PI = 0.7978845608028654f;

template <typename T>
class Gelu {
public:
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, const GeluTilingData* tilingData);
    __aicore__ inline void Process();

private:
    __aicore__ inline void CopyIn(int64_t progress, uint32_t count);
    __aicore__ inline void CopyOut(int64_t progress, uint32_t count);
    __aicore__ inline void Compute(uint32_t count);
    __aicore__ inline void Evaluate(const LocalTensor<float>& y, const LocalTensor<float>& x, uint32_t count);

private:
    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueueX;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outputQueueY;

    TBuf<QuePosition::VECCALC> polynomial;
    TBuf<QuePosition::VECCALC> coefficients;
    TBuf<QuePosition::VECCALC> convertedX;
    TBuf<QuePosition::VECCALC> convertedY;

    GlobalTensor<T> inputGMX;
    GlobalTensor<T> outputGMY;

    int64_t blockLength_ = 0;
    int64_t ubLength_ = 0;
};

template <typename T>
__aicore__ inline void Gelu<T>::Init(GM_ADDR x, GM_ADDR y, const GeluTilingData* tilingData)
{
    if (tilingData == nullptr || tilingData->totalNum <= 0 ||
        tilingData->blockFactor <= 0 || tilingData->ubFactor <= 0) {
        return;
    }
    const int64_t start = static_cast<int64_t>(GetBlockIdx()) * tilingData->blockFactor;
    const int64_t left = tilingData->totalNum - start;
    if (left <= 0) {
        return;
    }
    blockLength_ = left < tilingData->blockFactor ? left : tilingData->blockFactor;
    ubLength_ = tilingData->ubFactor;
    inputGMX.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x) + start, blockLength_);
    outputGMY.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(y) + start, blockLength_);
    pipe.InitBuffer(inputQueueX, BUFFER_NUM, ubLength_ * sizeof(T));
    pipe.InitBuffer(outputQueueY, BUFFER_NUM, ubLength_ * sizeof(T));
    pipe.InitBuffer(polynomial, ubLength_ * sizeof(float));
    pipe.InitBuffer(coefficients, ubLength_ * sizeof(float));
    if constexpr (sizeof(T) == sizeof(half)) {
        pipe.InitBuffer(convertedX, ubLength_ * sizeof(float));
        pipe.InitBuffer(convertedY, ubLength_ * sizeof(float));
    }
}

template <typename T>
__aicore__ inline void Gelu<T>::CopyIn(int64_t progress, uint32_t count)
{
    auto x = inputQueueX.AllocTensor<T>();
    constexpr uint32_t alignment = DMA_BYTES / sizeof(T);
    const uint32_t tail = count % alignment;
    if (tail == 0) {
        DataCopy(x, inputGMX[progress], count);
    } else {
        const DataCopyExtParams bytes{1, count * static_cast<uint32_t>(sizeof(T)), 0, 0, 0};
        const auto pad = static_cast<uint8_t>(alignment - tail);
        DataCopyPad(x, inputGMX[progress], bytes, DataCopyPadExtParams<T>{true, 0, pad, T(0)});
    }
    inputQueueX.EnQue(x);
}

template <typename T>
__aicore__ inline void Gelu<T>::Evaluate(const LocalTensor<float>& y, const LocalTensor<float>& x, uint32_t count)
{
    auto p = polynomial.Get<float>();
    auto c = coefficients.Get<float>();
    // Evaluate x + 0.044715 * x^3 without overwriting the input needed at the end.
    Mul(p, x, x, count);
    Duplicate(c, CUBIC_COEFF, count);
    PipeBarrier<PIPE_V>();
    Mul(p, p, x, count);
    PipeBarrier<PIPE_V>();
    Mul(p, p, c, count);
    PipeBarrier<PIPE_V>();
    Add(p, p, x, count);
    Duplicate(c, SQRT_TWO_OVER_PI, count);
    PipeBarrier<PIPE_V>();
    Mul(p, p, c, count);
    PipeBarrier<PIPE_V>();

    // Use the SDK-managed scratch space. The coefficient tile stays independent.
    AscendC::Tanh(y, p, count);
    PipeBarrier<PIPE_V>();
    Duplicate(c, 1.0f, count);
    PipeBarrier<PIPE_V>();
    Add(y, y, c, count);
    PipeBarrier<PIPE_V>();
    Duplicate(c, 0.5f, count);
    PipeBarrier<PIPE_V>();
    Mul(y, y, c, count);
    PipeBarrier<PIPE_V>();
    Mul(y, y, x, count);
    PipeBarrier<PIPE_V>();
}

template <typename T>
__aicore__ inline void Gelu<T>::Compute(uint32_t count)
{
    auto x = inputQueueX.DeQue<T>();
    auto y = outputQueueY.AllocTensor<T>();
    if constexpr (sizeof(T) == sizeof(half)) {
        auto x32 = convertedX.Get<float>();
        auto y32 = convertedY.Get<float>();
        Cast(x32, x, RoundMode::CAST_NONE, count);
        PipeBarrier<PIPE_V>();
        Evaluate(y32, x32, count);
        Cast(y, y32, RoundMode::CAST_RINT, count);
        PipeBarrier<PIPE_V>();
    } else {
        Evaluate(y, x, count);
    }
    outputQueueY.EnQue(y);
    inputQueueX.FreeTensor(x);
}

template <typename T>
__aicore__ inline void Gelu<T>::CopyOut(int64_t progress, uint32_t count)
{
    auto y = outputQueueY.DeQue<T>();
    if (count % (DMA_BYTES / sizeof(T)) == 0) {
        DataCopy(outputGMY[progress], y, count);
    } else {
        const DataCopyExtParams bytes{1, count * static_cast<uint32_t>(sizeof(T)), 0, 0, 0};
        DataCopyPad(outputGMY[progress], y, bytes);
    }
    outputQueueY.FreeTensor(y);
}

template <typename T>
__aicore__ inline void Gelu<T>::Process()
{
    for (int64_t offset = 0; offset < blockLength_; offset += ubLength_) {
        const int64_t left = blockLength_ - offset;
        const auto count = static_cast<uint32_t>(left < ubLength_ ? left : ubLength_);
        CopyIn(offset, count);
        Compute(count);
        CopyOut(offset, count);
    }
}

} // namespace NsGelu
#endif // GELU_H
