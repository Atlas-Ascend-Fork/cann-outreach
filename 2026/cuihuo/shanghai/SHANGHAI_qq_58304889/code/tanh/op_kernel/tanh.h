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
    TBuf<QuePosition::VECCALC> calculation;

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
    blockLength_ = remaining < tilingData->blockFactor ? remaining : tilingData->blockFactor;
    if (blockLength_ <= 0) {
        return;
    }
    ubLength_ = tilingData->ubFactor;
    inputGMX.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x) + offset, blockLength_);
    outputGMY.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(y) + offset, blockLength_);
    pipe.InitBuffer(inputQueueX, BUFFER_NUM, ubLength_ * sizeof(T));
    pipe.InitBuffer(outputQueueY, BUFFER_NUM, ubLength_ * sizeof(T));
    pipe.InitBuffer(calculation, 2 * ubLength_ * sizeof(float));
}

template <typename T>
__aicore__ inline void Tanh<T>::CopyIn(int64_t progress, int64_t currentNum)
{
    LocalTensor<T> localX = inputQueueX.AllocTensor<T>();
    DataCopyExtParams copy{1, static_cast<uint32_t>(currentNum * sizeof(T)), 0, 0, 0};
    DataCopyPad(localX, inputGMX[progress * ubLength_], copy, DataCopyPadExtParams<T>{false, 0, 0, 0});
    inputQueueX.EnQue(localX);
}

template <typename T>
__aicore__ inline void Tanh<T>::Compute(int64_t currentNum)
{
    LocalTensor<T> localX = inputQueueX.DeQue<T>();
    LocalTensor<T> localY = outputQueueY.AllocTensor<T>();
    LocalTensor<float> numerator = calculation.Get<float>();
    LocalTensor<float> denominator = numerator[ubLength_];
    const int32_t count = static_cast<int32_t>(currentNum);

    // 在 FP32 中计算 (exp(2x) - 1) / (exp(2x) + 1)。截断处的 tanh 已舍入到 ±1。
    if constexpr (sizeof(T) == sizeof(half)) {
        Cast(numerator, localX, RoundMode::CAST_NONE, count);
        PipeBarrier<PIPE_V>();
        Mins(numerator, numerator, 10.0f, count);
    } else {
        Mins(numerator, localX, 10.0f, count);
    }
    PipeBarrier<PIPE_V>();
    Maxs(numerator, numerator, -10.0f, count);
    PipeBarrier<PIPE_V>();
    Muls(numerator, numerator, 2.0f, count);
    PipeBarrier<PIPE_V>();
    Exp(numerator, numerator, count);
    PipeBarrier<PIPE_V>();
    Adds(denominator, numerator, 1.0f, count);
    PipeBarrier<PIPE_V>();
    Adds(numerator, numerator, -1.0f, count);
    PipeBarrier<PIPE_V>();
    if constexpr (sizeof(T) == sizeof(half)) {
        Div(numerator, numerator, denominator, count);
        PipeBarrier<PIPE_V>();
        Cast(localY, numerator, RoundMode::CAST_RINT, count);
    } else {
        Div(localY, numerator, denominator, count);
    }
    outputQueueY.EnQue(localY);
    inputQueueX.FreeTensor(localX);
}

template <typename T>
__aicore__ inline void Tanh<T>::CopyOut(int64_t progress, int64_t currentNum)
{
    LocalTensor<T> localY = outputQueueY.DeQue<T>();
    DataCopyExtParams copy{1, static_cast<uint32_t>(currentNum * sizeof(T)), 0, 0, 0};
    DataCopyPad(outputGMY[progress * ubLength_], localY, copy);
    outputQueueY.FreeTensor(localY);
}

template <typename T>
__aicore__ inline void Tanh<T>::Process()
{
    int64_t remaining = blockLength_;
    for (int64_t progress = 0; remaining > 0; ++progress) {
        const int64_t currentNum = remaining < ubLength_ ? remaining : ubLength_;
        CopyIn(progress, currentNum);
        Compute(currentNum);
        CopyOut(progress, currentNum);
        remaining -= currentNum;
    }
}

} // namespace NsTanh
#endif // TANH_H
