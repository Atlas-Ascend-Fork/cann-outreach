/*!
 * \file gelu.h
 * \brief Gelu 算子 kernel 类定义
 */

#ifndef GELU_H
#define GELU_H

#include <type_traits>

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "gelu_tiling_data.h"
#include "gelu_tiling_key.h"

namespace NsGelu {

using namespace AscendC;

constexpr int32_t BUFFER_NUM = 2;
constexpr float GELU_SQRT_EIGHT_OVER_PI = 1.5957691216057308f;
constexpr float GELU_CUBIC_COEF = 0.044715f;
constexpr float GELU_INV_CUBIC_COEF = 1.0f / GELU_CUBIC_COEF;
constexpr float GELU_NEG_SCALED_COEF = -GELU_SQRT_EIGHT_OVER_PI * GELU_CUBIC_COEF;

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

    TBuf<TPosition::VECCALC> xCalcBuf;
    TBuf<TPosition::VECCALC> cubicBuf;
    TBuf<TPosition::VECCALC> expBuf;
    TBuf<TPosition::VECCALC> yCalcBuf;

    LocalTensor<float> xF;
    LocalTensor<float> cubicF;
    LocalTensor<float> expF;
    LocalTensor<float> yF;

    GlobalTensor<T> inputGMX;
    GlobalTensor<T> outputGMY;

    int64_t totalNum_ = 0;
    int64_t blockLength_ = 0;
    int64_t ubLength_ = 0;
};

// TODO: 实现具体的 kernel 逻辑
template <typename T>
__aicore__ inline void Gelu<T>::Init(GM_ADDR x, GM_ADDR y, const GeluTilingData* tilingData)
{
    // TODO: 实现 Init 逻辑
    totalNum_ = tilingData->totalNum;
    blockLength_ = tilingData->blockFactor;
    ubLength_ = tilingData->ubFactor;
    if (ubLength_ <= 0) {
        ubLength_ = blockLength_;
    }

    inputGMX.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x), totalNum_);
    outputGMY.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(y), totalNum_);

    pipe.InitBuffer(inputQueueX, BUFFER_NUM, static_cast<uint32_t>(ubLength_ * sizeof(T)));
    pipe.InitBuffer(outputQueueY, BUFFER_NUM, static_cast<uint32_t>(ubLength_ * sizeof(T)));

    pipe.InitBuffer(xCalcBuf, static_cast<uint32_t>(ubLength_ * sizeof(float)));
    pipe.InitBuffer(cubicBuf, static_cast<uint32_t>(ubLength_ * sizeof(float)));
    pipe.InitBuffer(expBuf, static_cast<uint32_t>(ubLength_ * sizeof(float)));
    pipe.InitBuffer(yCalcBuf, static_cast<uint32_t>(ubLength_ * sizeof(float)));

    xF = xCalcBuf.Get<float>();
    cubicF = cubicBuf.Get<float>();
    expF = expBuf.Get<float>();
    yF = yCalcBuf.Get<float>();
}

template <typename T>
__aicore__ inline void Gelu<T>::CopyIn(int64_t progress, int64_t currentNum)
{
    // TODO: 实现 CopyIn 逻辑
    LocalTensor<T> xLocal = inputQueueX.AllocTensor<T>();
    DataCopy(xLocal, inputGMX[progress], static_cast<uint32_t>(currentNum));
    inputQueueX.EnQue(xLocal);
}

template <typename T>
__aicore__ inline void Gelu<T>::Compute(int64_t currentNum)
{
    // TODO: 实现 Compute 逻辑
    LocalTensor<T> xLocal = inputQueueX.DeQue<T>();
    LocalTensor<T> yLocal = outputQueueY.AllocTensor<T>();
    const int32_t count = static_cast<int32_t>(currentNum);
    const uint32_t copyCount = static_cast<uint32_t>(currentNum);

    if constexpr (std::is_same_v<T, half>) {
        Cast(xF, xLocal, RoundMode::CAST_NONE, copyCount);
    } else {
        DataCopy(xF, xLocal, copyCount);
    }

    Mul(cubicF, xF, xF, count);
    Mul(cubicF, cubicF, xF, count);
    Axpy(cubicF, xF, GELU_INV_CUBIC_COEF, count);
    Muls(cubicF, cubicF, GELU_NEG_SCALED_COEF, count);

    Exp(expF, cubicF, count);
    Adds(expF, expF, 1.0f, count);
    Div(yF, xF, expF, count);

    if constexpr (std::is_same_v<T, half>) {
        Cast(yLocal, yF, RoundMode::CAST_RINT, copyCount);
    } else {
        DataCopy(yLocal, yF, copyCount);
    }

    outputQueueY.EnQue(yLocal);
    inputQueueX.FreeTensor(xLocal);
}

template <typename T>
__aicore__ inline void Gelu<T>::CopyOut(int64_t progress, int64_t currentNum)
{
    // TODO: 实现 CopyOut 逻辑
    LocalTensor<T> yLocal = outputQueueY.DeQue<T>();
    DataCopy(outputGMY[progress], yLocal, static_cast<uint32_t>(currentNum));
    outputQueueY.FreeTensor(yLocal);
}

template <typename T>
__aicore__ inline void Gelu<T>::Process()
{
    // TODO: 实现 Process 逻辑
    const int64_t blockIdx = GetBlockIdx();
    const int64_t start = blockIdx * blockLength_;
    if (start >= totalNum_) {
        return;
    }

    const int64_t validNum =
        (blockLength_ < totalNum_ - start) ? blockLength_ : (totalNum_ - start);
    for (int64_t progress = 0; progress < validNum; progress += ubLength_) {
        const int64_t currentNum = (ubLength_ < validNum - progress) ? ubLength_ : (validNum - progress);
        CopyIn(start + progress, currentNum);
        Compute(currentNum);
        CopyOut(start + progress, currentNum);
    }
}

} // namespace NsGelu
#endif // GELU_H
