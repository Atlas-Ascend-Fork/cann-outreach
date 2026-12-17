/*!
 * \file silu.h
 * \brief Silu 算子 kernel 类定义
 */

#ifndef SILU_H
#define SILU_H

#include "kernel_operator.h"
#if __has_include("adv_api/activation/sigmoid.h")
#include "adv_api/activation/sigmoid.h"
#elif __has_include("activation/sigmoid.h")
#include "activation/sigmoid.h"
#else
#include "lib/activation/sigmoid.h"
#endif
#include "kernel_tiling/kernel_tiling.h"
#include "silu_tiling_data.h"
#include "silu_tiling_key.h"

namespace NsSilu {

using namespace AscendC;

constexpr int32_t BUFFER_NUM = 2;

template <typename T>
class Silu {
public:
    __aicore__ inline Silu(){};

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, const SiluTilingData* tilingData);
    __aicore__ inline void Process();

private:
    __aicore__ inline void CopyIn(int64_t progress, int64_t currentNum);
    __aicore__ inline void CopyOut(int64_t progress, int64_t currentNum);
    __aicore__ inline void Compute(int64_t currentNum);

private:
    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueueX;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outputQueueY;
    TBuf<QuePosition::VECCALC> sigmoidScratch;
    TBuf<QuePosition::VECCALC> floatInput;
    TBuf<QuePosition::VECCALC> floatOutput;

    GlobalTensor<T> inputGMX;
    GlobalTensor<T> outputGMY;

    int64_t blockLength_ = 0;
    int64_t ubLength_ = 0;
};

template <typename T>
__aicore__ inline void Silu<T>::Init(GM_ADDR x, GM_ADDR y, const SiluTilingData* tilingData)
{
    const int64_t offset = static_cast<int64_t>(GetBlockIdx()) * tilingData->blockFactor;
    const int64_t remaining = tilingData->totalNum - offset;
    blockLength_ = remaining < tilingData->blockFactor ? remaining : tilingData->blockFactor;
    ubLength_ = tilingData->ubFactor;

    inputGMX.SetGlobalBuffer((__gm__ T*)x + offset, blockLength_);
    outputGMY.SetGlobalBuffer((__gm__ T*)y + offset, blockLength_);
    const auto ioBytes = static_cast<uint32_t>(ubLength_ * sizeof(T));
    const auto floatBytes = static_cast<uint32_t>(ubLength_ * sizeof(float));
    pipe.InitBuffer(inputQueueX, BUFFER_NUM, ioBytes);
    pipe.InitBuffer(outputQueueY, BUFFER_NUM, ioBytes);
    pipe.InitBuffer(sigmoidScratch, floatBytes);
    if constexpr (sizeof(T) == sizeof(half)) {
        pipe.InitBuffer(floatInput, floatBytes);
        pipe.InitBuffer(floatOutput, floatBytes);
    }
}

template <typename T>
__aicore__ inline void Silu<T>::CopyIn(int64_t progress, int64_t currentNum)
{
    auto xLocal = inputQueueX.AllocTensor<T>();
    DataCopy(xLocal, inputGMX[progress], static_cast<uint32_t>(currentNum));
    inputQueueX.EnQue(xLocal);
}

template <typename T>
__aicore__ inline void Silu<T>::Compute(int64_t currentNum)
{
    auto xLocal = inputQueueX.DeQue<T>();
    auto yLocal = outputQueueY.AllocTensor<T>();
    const auto count = static_cast<int32_t>(currentNum);
    auto scratch = sigmoidScratch.Get<uint8_t>();

    if constexpr (sizeof(T) == sizeof(half)) {
        // Round once after the multiplication, as in the reference implementation.
        auto xFloat = floatInput.Get<float>();
        auto yFloat = floatOutput.Get<float>();
        Cast(xFloat, xLocal, RoundMode::CAST_NONE, count);
        PipeBarrier<PIPE_V>();
        Sigmoid(yFloat, xFloat, scratch, static_cast<uint32_t>(count));
        PipeBarrier<PIPE_V>();
        Mul(yFloat, yFloat, xFloat, count);
        PipeBarrier<PIPE_V>();
        Cast(yLocal, yFloat, RoundMode::CAST_RINT, count);
    } else {
        Sigmoid(yLocal, xLocal, scratch, static_cast<uint32_t>(count));
        PipeBarrier<PIPE_V>();
        Mul(yLocal, yLocal, xLocal, count);
    }

    outputQueueY.EnQue(yLocal);
    inputQueueX.FreeTensor(xLocal);
}

template <typename T>
__aicore__ inline void Silu<T>::CopyOut(int64_t progress, int64_t currentNum)
{
    auto yLocal = outputQueueY.DeQue<T>();
    DataCopy(outputGMY[progress], yLocal, static_cast<uint32_t>(currentNum));
    outputQueueY.FreeTensor(yLocal);
}

template <typename T>
__aicore__ inline void Silu<T>::Process()
{
    for (int64_t offset = 0; offset < blockLength_; offset += ubLength_) {
        const int64_t remaining = blockLength_ - offset;
        const int64_t count = remaining < ubLength_ ? remaining : ubLength_;
        CopyIn(offset, count);
        Compute(count);
        CopyOut(offset, count);
    }
}

} // namespace NsSilu
#endif // SILU_H
