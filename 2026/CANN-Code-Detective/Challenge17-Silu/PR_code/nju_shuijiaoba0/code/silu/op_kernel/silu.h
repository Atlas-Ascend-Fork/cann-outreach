/*!
 * \file silu.h
 * \brief Silu 算子 kernel 类定义
 */

#ifndef SILU_H
#define SILU_H

#include "kernel_operator.h"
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
    // float16 场景下用于 float32 中间计算
    TBuf<QuePosition::VECCALC> tmpBufX;
    TBuf<QuePosition::VECCALC> tmpBufY;

    GlobalTensor<T> inputGMX;
    GlobalTensor<T> outputGMY;

    int64_t blockLength_ = 0;
    int64_t ubLength_ = 0;
};

template <typename T>
__aicore__ inline void Silu<T>::Init(GM_ADDR x, GM_ADDR y, const SiluTilingData* tilingData)
{
    const int64_t blockIdx = static_cast<int64_t>(AscendC::GetBlockIdx());
    int64_t remainderLength = tilingData->totalNum - tilingData->blockFactor * blockIdx;
    blockLength_ = (remainderLength > tilingData->blockFactor) ? tilingData->blockFactor : remainderLength;
    if (blockLength_ < 0) {
        blockLength_ = 0;
    }
    ubLength_ = (tilingData->ubFactor > 0) ? tilingData->ubFactor : 1;

    inputGMX.SetGlobalBuffer((__gm__ T*)x + tilingData->blockFactor * blockIdx, blockLength_);
    outputGMY.SetGlobalBuffer((__gm__ T*)y + tilingData->blockFactor * blockIdx, blockLength_);

    pipe.InitBuffer(inputQueueX, BUFFER_NUM, ubLength_ * sizeof(T));
    pipe.InitBuffer(outputQueueY, BUFFER_NUM, ubLength_ * sizeof(T));
    if constexpr (sizeof(T) == sizeof(half)) {
        pipe.InitBuffer(tmpBufX, ubLength_ * sizeof(float));
        pipe.InitBuffer(tmpBufY, ubLength_ * sizeof(float));
    }
}

template <typename T>
__aicore__ inline void Silu<T>::CopyIn(int64_t progress, int64_t currentNum)
{
    LocalTensor<T> xLocal = inputQueueX.template AllocTensor<T>();
    DataCopyExtParams copyParams{1, static_cast<uint32_t>(currentNum * sizeof(T)), 0, 0, 0};
    DataCopyPadExtParams<T> padParams{false, 0, 0, static_cast<T>(0)};
    DataCopyPad(xLocal, inputGMX[progress * ubLength_], copyParams, padParams);
    inputQueueX.EnQue(xLocal);
}

template <typename T>
__aicore__ inline void Silu<T>::Compute(int64_t currentNum)
{
    LocalTensor<T> xLocal = inputQueueX.template DeQue<T>();
    LocalTensor<T> yLocal = outputQueueY.template AllocTensor<T>();
    const uint32_t count = static_cast<uint32_t>(currentNum);

    // y = x * sigmoid(x) = x / (1 + exp(-x))
    if constexpr (sizeof(T) == sizeof(float)) {
        Muls(yLocal, xLocal, static_cast<T>(-1), count);
        PipeBarrier<PIPE_V>();
        Exp(yLocal, yLocal, count);
        PipeBarrier<PIPE_V>();
        Adds(yLocal, yLocal, static_cast<T>(1), count);
        PipeBarrier<PIPE_V>();
        Div(yLocal, xLocal, yLocal, count);
    } else {
        // float16：转 float32 计算，保证精度，最后按就近舍入转回 float16
        LocalTensor<float> xFloat = tmpBufX.template Get<float>();
        LocalTensor<float> yFloat = tmpBufY.template Get<float>();
        Cast(xFloat, xLocal, RoundMode::CAST_NONE, count);
        PipeBarrier<PIPE_V>();
        Muls(yFloat, xFloat, static_cast<float>(-1), count);
        PipeBarrier<PIPE_V>();
        Exp(yFloat, yFloat, count);
        PipeBarrier<PIPE_V>();
        Adds(yFloat, yFloat, static_cast<float>(1), count);
        PipeBarrier<PIPE_V>();
        Div(yFloat, xFloat, yFloat, count);
        PipeBarrier<PIPE_V>();
        Cast(yLocal, yFloat, RoundMode::CAST_RINT, count);
    }

    outputQueueY.template EnQue<T>(yLocal);
    inputQueueX.FreeTensor(xLocal);
}

template <typename T>
__aicore__ inline void Silu<T>::CopyOut(int64_t progress, int64_t currentNum)
{
    LocalTensor<T> yLocal = outputQueueY.template DeQue<T>();
    DataCopyExtParams copyParams{1, static_cast<uint32_t>(currentNum * sizeof(T)), 0, 0, 0};
    DataCopyPad(outputGMY[progress * ubLength_], yLocal, copyParams);
    outputQueueY.FreeTensor(yLocal);
}

template <typename T>
__aicore__ inline void Silu<T>::Process()
{
    if (blockLength_ <= 0) {
        return;
    }
    const int64_t loopCount = (blockLength_ + ubLength_ - 1) / ubLength_;
    for (int64_t i = 0; i < loopCount; i++) {
        int64_t currentNum = (i == (loopCount - 1)) ? (blockLength_ - ubLength_ * i) : ubLength_;
        CopyIn(i, currentNum);
        Compute(currentNum);
        CopyOut(i, currentNum);
    }
}

} // namespace NsSilu
#endif // SILU_H
