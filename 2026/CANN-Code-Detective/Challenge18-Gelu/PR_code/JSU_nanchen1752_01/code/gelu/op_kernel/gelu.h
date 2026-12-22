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
    TBuf<TPosition::VECCALC> tmpBuf1;
    TBuf<TPosition::VECCALC> tmpBuf2;

    GlobalTensor<T> inputGMX;
    GlobalTensor<T> outputGMY;

    int64_t blockLength_ = 0;
    int64_t ubLength_ = 0;
};

template <typename T>
__aicore__ inline void Gelu<T>::Init(GM_ADDR x, GM_ADDR y, const GeluTilingData* tilingData)
{
    const int64_t offset = GetBlockIdx() * tilingData->blockFactor;
    const int64_t remaining = tilingData->totalNum - offset;
    blockLength_ = remaining > tilingData->blockFactor ? tilingData->blockFactor : remaining;
    if (blockLength_ < 0) {
        blockLength_ = 0;
    }
    ubLength_ = tilingData->ubFactor;

    if (blockLength_ > 0) {
        inputGMX.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x) + offset, blockLength_);
        outputGMY.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(y) + offset, blockLength_);
    }

    pipe.InitBuffer(inputQueueX, BUFFER_NUM, ubLength_ * sizeof(T));
    pipe.InitBuffer(outputQueueY, BUFFER_NUM, ubLength_ * sizeof(T));
    pipe.InitBuffer(tmpBuf1, ubLength_ * sizeof(float));
    if constexpr (sizeof(T) == sizeof(half)) {
        pipe.InitBuffer(tmpBuf2, ubLength_ * sizeof(float));
    }
}

template <typename T>
__aicore__ inline void Gelu<T>::CopyIn(int64_t progress, int64_t currentNum)
{
    LocalTensor<T> xLocal = inputQueueX.AllocTensor<T>();
    DataCopyExtParams params{1, static_cast<uint32_t>(currentNum * sizeof(T)), 0, 0, 0};
    DataCopyPadExtParams<T> padding{false, 0, 0, 0};
    DataCopyPad(xLocal, inputGMX[progress], params, padding);
    inputQueueX.EnQue(xLocal);
}

template <typename T>
__aicore__ inline void Gelu<T>::Compute(int64_t currentNum)
{
    // 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
    // == x / (1 + exp(-2 * sqrt(2/pi) * (x + 0.044715 * x^3)))
    constexpr float NEG2_GELU_K = -1.5957691216057308f;
    constexpr float GELU_B = 0.044715f;

    LocalTensor<T> xLocal = inputQueueX.DeQue<T>();
    LocalTensor<T> yLocal = outputQueueY.AllocTensor<T>();
    LocalTensor<float> tmp1 = tmpBuf1.Get<float>();

    if constexpr (sizeof(T) == sizeof(half)) {
        LocalTensor<float> tmp2 = tmpBuf2.Get<float>();
        AscendC::Cast(tmp1, xLocal, RoundMode::CAST_NONE, currentNum);
        AscendC::Mul(tmp2, tmp1, tmp1, currentNum);
        AscendC::Mul(tmp2, tmp2, tmp1, currentNum);
        AscendC::Muls(tmp2, tmp2, GELU_B, currentNum);
        AscendC::Add(tmp2, tmp1, tmp2, currentNum);
        AscendC::Muls(tmp2, tmp2, NEG2_GELU_K, currentNum);
        AscendC::Maxs(tmp2, tmp2, -88.0f, currentNum);
        AscendC::Mins(tmp2, tmp2, 88.0f, currentNum);
        AscendC::Exp(tmp2, tmp2, currentNum);
        AscendC::Adds(tmp2, tmp2, 1.0f, currentNum);
        AscendC::Div(tmp1, tmp1, tmp2, currentNum);
        AscendC::Cast(yLocal, tmp1, RoundMode::CAST_RINT, currentNum);
    } else {
        AscendC::Mul(tmp1, xLocal, xLocal, currentNum);
        AscendC::Mul(tmp1, tmp1, xLocal, currentNum);
        AscendC::Muls(tmp1, tmp1, GELU_B, currentNum);
        AscendC::Add(tmp1, xLocal, tmp1, currentNum);
        AscendC::Muls(tmp1, tmp1, NEG2_GELU_K, currentNum);
        AscendC::Maxs(tmp1, tmp1, -88.0f, currentNum);
        AscendC::Mins(tmp1, tmp1, 88.0f, currentNum);
        AscendC::Exp(tmp1, tmp1, currentNum);
        AscendC::Adds(tmp1, tmp1, 1.0f, currentNum);
        AscendC::Div(yLocal, xLocal, tmp1, currentNum);
    }

    outputQueueY.EnQue(yLocal);
    inputQueueX.FreeTensor(xLocal);
}

template <typename T>
__aicore__ inline void Gelu<T>::CopyOut(int64_t progress, int64_t currentNum)
{
    LocalTensor<T> yLocal = outputQueueY.DeQue<T>();
    DataCopyExtParams params{1, static_cast<uint32_t>(currentNum * sizeof(T)), 0, 0, 0};
    DataCopyPad(outputGMY[progress], yLocal, params);
    outputQueueY.FreeTensor(yLocal);
}

template <typename T>
__aicore__ inline void Gelu<T>::Process()
{
    for (int64_t progress = 0; progress < blockLength_; progress += ubLength_) {
        const int64_t remaining = blockLength_ - progress;
        const int64_t currentNum = remaining < ubLength_ ? remaining : ubLength_;
        CopyIn(progress, currentNum);
        Compute(currentNum);
        CopyOut(progress, currentNum);
    }
}

} // namespace NsGelu
#endif // GELU_H
