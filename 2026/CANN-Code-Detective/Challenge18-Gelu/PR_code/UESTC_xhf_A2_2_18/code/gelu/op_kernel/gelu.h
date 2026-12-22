/*!
 * \file gelu.h
 * \brief Gelu vector kernel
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
constexpr uint32_t COPY_ALIGN_BYTES = 32;
constexpr float GELU_B = 0.044715f;
constexpr float GELU_K = 0.7978845608028654f;

template <typename T>
class Gelu {
public:
    __aicore__ inline Gelu() {};
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, const GeluTilingData* tilingData);
    __aicore__ inline void Process();

private:
    __aicore__ inline void CopyIn(int64_t offset, int64_t currentNum);
    __aicore__ inline void CopyOut(int64_t offset, int64_t currentNum);
    __aicore__ inline void Compute(int64_t currentNum);
    __aicore__ inline void ComputeFloat(LocalTensor<float> y, LocalTensor<float> x, uint32_t count);

    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueueX;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outputQueueY;
    TBuf<QuePosition::VECCALC> polynomial;
    TBuf<QuePosition::VECCALC> convertedInput;
    TBuf<QuePosition::VECCALC> convertedOutput;
    GlobalTensor<T> inputGMX;
    GlobalTensor<T> outputGMY;
    int64_t blockLength_ = 0;
    int64_t ubLength_ = 0;
};

template <typename T>
__aicore__ inline void Gelu<T>::Init(GM_ADDR x, GM_ADDR y, const GeluTilingData* tilingData)
{
    const int64_t offset = static_cast<int64_t>(GetBlockIdx()) * tilingData->blockFactor;
    const int64_t remaining = tilingData->totalNum - offset;
    if (remaining <= 0 || tilingData->ubFactor <= 0) {
        return;
    }
    blockLength_ = remaining < tilingData->blockFactor ? remaining : tilingData->blockFactor;
    ubLength_ = tilingData->ubFactor;
    inputGMX.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x) + offset, blockLength_);
    outputGMY.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(y) + offset, blockLength_);
    pipe.InitBuffer(inputQueueX, BUFFER_NUM, ubLength_ * sizeof(T));
    pipe.InitBuffer(outputQueueY, BUFFER_NUM, ubLength_ * sizeof(T));
    pipe.InitBuffer(polynomial, ubLength_ * sizeof(float));
    if constexpr (sizeof(T) == sizeof(half)) {
        pipe.InitBuffer(convertedInput, ubLength_ * sizeof(float));
        pipe.InitBuffer(convertedOutput, ubLength_ * sizeof(float));
    }
}

template <typename T>
__aicore__ inline void Gelu<T>::CopyIn(int64_t offset, int64_t currentNum)
{
    auto x = inputQueueX.AllocTensor<T>();
    const uint32_t bytes = static_cast<uint32_t>(currentNum * sizeof(T));
    if (bytes % COPY_ALIGN_BYTES == 0) {
        DataCopy(x, inputGMX[offset], static_cast<uint32_t>(currentNum));
    } else {
        DataCopyPad(x, inputGMX[offset], DataCopyExtParams{1, bytes, 0, 0, 0},
                    DataCopyPadExtParams<T>{false, 0, 0, 0});
    }
    inputQueueX.EnQue(x);
}

template <typename T>
__aicore__ inline void Gelu<T>::ComputeFloat(LocalTensor<float> y, LocalTensor<float> x, uint32_t count)
{
    auto p = polynomial.Get<float>();
    // p = sqrt(2/pi) * (x + 0.044715 * x^3)
    Mul(p, x, x, count);
    PipeBarrier<PIPE_V>();
    Muls(p, p, GELU_B, count);
    PipeBarrier<PIPE_V>();
    Mul(p, p, x, count);
    PipeBarrier<PIPE_V>();
    Add(p, p, x, count);
    PipeBarrier<PIPE_V>();
    Muls(p, p, GELU_K, count);
    PipeBarrier<PIPE_V>();
    // Tanh requires distinct source and destination tensors.
    Tanh(y, p, count);
    PipeBarrier<PIPE_V>();
    Adds(y, y, 1.0f, count);
    PipeBarrier<PIPE_V>();
    Muls(y, y, 0.5f, count);
    PipeBarrier<PIPE_V>();
    Mul(y, y, x, count);
}

template <typename T>
__aicore__ inline void Gelu<T>::Compute(int64_t currentNum)
{
    auto x = inputQueueX.DeQue<T>();
    auto y = outputQueueY.AllocTensor<T>();
    const uint32_t count = static_cast<uint32_t>(currentNum);
    if constexpr (sizeof(T) == sizeof(half)) {
        auto fpX = convertedInput.Get<float>();
        auto fpY = convertedOutput.Get<float>();
        Cast(fpX, x, RoundMode::CAST_NONE, count);
        PipeBarrier<PIPE_V>();
        ComputeFloat(fpY, fpX, count);
        PipeBarrier<PIPE_V>();
        Cast(y, fpY, RoundMode::CAST_RINT, count);
    } else {
        ComputeFloat(y, x, count);
    }
    outputQueueY.EnQue(y);
    inputQueueX.FreeTensor(x);
}

template <typename T>
__aicore__ inline void Gelu<T>::CopyOut(int64_t offset, int64_t currentNum)
{
    auto y = outputQueueY.DeQue<T>();
    const uint32_t bytes = static_cast<uint32_t>(currentNum * sizeof(T));
    if (bytes % COPY_ALIGN_BYTES == 0) {
        DataCopy(outputGMY[offset], y, static_cast<uint32_t>(currentNum));
    } else {
        DataCopyPad(outputGMY[offset], y, DataCopyExtParams{1, bytes, 0, 0, 0});
    }
    outputQueueY.FreeTensor(y);
}

template <typename T>
__aicore__ inline void Gelu<T>::Process()
{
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
