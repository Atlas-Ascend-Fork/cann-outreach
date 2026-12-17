/*!
 * \file gelu.h
 * \brief Double-buffered Gelu with float32 intermediate calculations.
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
constexpr float GELU_B = 0.044715f;
constexpr float GELU_K = 0.7978845608028654f;

template <typename T>
class Gelu {
public:
    __aicore__ inline Gelu() {}
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, const GeluTilingData* tilingData);
    __aicore__ inline void Process();
private:
    __aicore__ inline void CopyIn(int64_t progress, int64_t currentNum);
    __aicore__ inline void CopyOut(int64_t progress, int64_t currentNum);
    __aicore__ inline void Compute(int64_t currentNum);
    __aicore__ inline void ComputeValue(const LocalTensor<float>& x, const LocalTensor<float>& work,
        const LocalTensor<float>& constant, uint32_t count);
    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueueX;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outputQueueY;
    TBuf<TPosition::VECCALC> floatInputBuffer;
    TBuf<TPosition::VECCALC> temporaryBuffer;
    GlobalTensor<T> inputGMX;
    GlobalTensor<T> outputGMY;
    int64_t blockLength_ = 0;
    int64_t ubLength_ = 0;
};

template <typename T>
__aicore__ inline void Gelu<T>::Init(GM_ADDR x, GM_ADDR y, const GeluTilingData* tilingData)
{
    const int64_t start = static_cast<int64_t>(GetBlockIdx()) * tilingData->blockFactor;
    const int64_t remaining = tilingData->totalNum - start;
    blockLength_ = remaining > 0 ? (remaining < tilingData->blockFactor ? remaining : tilingData->blockFactor) : 0;
    ubLength_ = tilingData->ubFactor;
    if (blockLength_ == 0 || ubLength_ <= 0) {
        return;
    }
    inputGMX.SetGlobalBuffer((__gm__ T*)x + start, blockLength_);
    outputGMY.SetGlobalBuffer((__gm__ T*)y + start, blockLength_);
    pipe.InitBuffer(inputQueueX, BUFFER_NUM, ubLength_ * sizeof(T));
    pipe.InitBuffer(outputQueueY, BUFFER_NUM, ubLength_ * sizeof(T));
    pipe.InitBuffer(floatInputBuffer, ubLength_ * sizeof(float));
    pipe.InitBuffer(temporaryBuffer, 2 * ubLength_ * sizeof(float));
}

template <typename T>
__aicore__ inline void Gelu<T>::CopyIn(int64_t progress, int64_t currentNum)
{
    auto local = inputQueueX.AllocTensor<T>();
    DataCopyExtParams params{1, static_cast<uint32_t>(currentNum * sizeof(T)), 0, 0, 0};
    DataCopyPadExtParams<T> padding{false, 0, 0, static_cast<T>(0)};
    DataCopyPad(local, inputGMX[progress * ubLength_], params, padding);
    inputQueueX.EnQue(local);
}

template <typename T>
__aicore__ inline void Gelu<T>::ComputeValue(const LocalTensor<float>& x, const LocalTensor<float>& work,
    const LocalTensor<float>& constant, uint32_t count)
{
    Mul(work, x, x, count);
    PipeBarrier<PIPE_V>();
    Mul(work, work, x, count);
    PipeBarrier<PIPE_V>();
    Duplicate(constant, GELU_B, count);
    PipeBarrier<PIPE_V>();
    Mul(work, work, constant, count);
    PipeBarrier<PIPE_V>();
    Add(work, work, x, count);
    PipeBarrier<PIPE_V>();
    Duplicate(constant, GELU_K, count);
    PipeBarrier<PIPE_V>();
    Mul(work, work, constant, count);
    PipeBarrier<PIPE_V>();
    if constexpr (sizeof(T) != sizeof(float)) {
        // 0.5 * (1 + tanh(u)) == 1 / (1 + exp(-2*u)).
        // This avoids an extra cancellation before the final half rounding.
        Muls(work, work, -2.0f, count);
        PipeBarrier<PIPE_V>();
        Exp(constant, work, count);
        PipeBarrier<PIPE_V>();
        Duplicate(work, 1.0f, count);
        PipeBarrier<PIPE_V>();
        Add(work, constant, work, count);
        PipeBarrier<PIPE_V>();
        Div(constant, x, work, count);
        PipeBarrier<PIPE_V>();
        return;
    }
    Tanh(constant, work, count);
    PipeBarrier<PIPE_V>();
    Duplicate(work, 1.0f, count);
    PipeBarrier<PIPE_V>();
    Add(constant, constant, work, count);
    PipeBarrier<PIPE_V>();
    Mul(constant, constant, x, count);
    PipeBarrier<PIPE_V>();
    Duplicate(work, 0.5f, count);
    PipeBarrier<PIPE_V>();
    Mul(constant, constant, work, count);
    PipeBarrier<PIPE_V>();
}

template <typename T>
__aicore__ inline void Gelu<T>::Compute(int64_t currentNum)
{
    auto input = inputQueueX.DeQue<T>();
    auto output = outputQueueY.AllocTensor<T>();
    auto x = floatInputBuffer.Get<float>();
    if constexpr (sizeof(T) == sizeof(float)) {
        x = input.template ReinterpretCast<float>();
    } else {
        Cast(x, input, RoundMode::CAST_NONE, currentNum);
        PipeBarrier<PIPE_V>();
    }
    auto work = temporaryBuffer.Get<float>();
    auto constant = work[ubLength_];
    ComputeValue(x, work, constant, static_cast<uint32_t>(currentNum));
    if constexpr (sizeof(T) == sizeof(float)) {
        Adds(output.template ReinterpretCast<float>(), constant, 0.0f, currentNum);
    } else {
        Cast(output, constant, RoundMode::CAST_RINT, currentNum);
    }
    outputQueueY.EnQue(output);
    inputQueueX.FreeTensor(input);
}

template <typename T>
__aicore__ inline void Gelu<T>::CopyOut(int64_t progress, int64_t currentNum)
{
    auto local = outputQueueY.DeQue<T>();
    DataCopyExtParams params{1, static_cast<uint32_t>(currentNum * sizeof(T)), 0, 0, 0};
    DataCopyPad(outputGMY[progress * ubLength_], local, params);
    outputQueueY.FreeTensor(local);
}

template <typename T>
__aicore__ inline void Gelu<T>::Process()
{
    for (int64_t offset = 0; offset < blockLength_; offset += ubLength_) {
        const int64_t remaining = blockLength_ - offset;
        const int64_t count = remaining < ubLength_ ? remaining : ubLength_;
        const int64_t progress = offset / ubLength_;
        CopyIn(progress, count);
        Compute(count);
        CopyOut(progress, count);
    }
}
} // namespace NsGelu
#endif // GELU_H
