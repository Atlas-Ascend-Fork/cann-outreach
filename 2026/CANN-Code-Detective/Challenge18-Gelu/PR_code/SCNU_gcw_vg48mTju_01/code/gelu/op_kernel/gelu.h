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

    GlobalTensor<T> inputGMX;
    GlobalTensor<T> outputGMY;

    TBuf<QuePosition::VECCALC> xfBuf;
    TBuf<QuePosition::VECCALC> tmpBuf;

    int64_t blockLength_ = 0;
    int64_t blockOffset_ = 0;
    int64_t ubLength_ = 0;
};

// Gelu（tanh 近似）: y = 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
// 统一升到 float 计算保证精度：xf 保存 float 版输入，tmp 依次承载
// x^3 -> 0.044715*x^3 -> x+... -> k*(...) -> tanh -> +1 -> *x -> *0.5。
template <typename T>
__aicore__ inline void Gelu<T>::Init(GM_ADDR x, GM_ADDR y, const GeluTilingData* tilingData)
{
    inputGMX.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x), tilingData->totalNum);
    outputGMY.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(y), tilingData->totalNum);

    blockOffset_ = static_cast<int64_t>(GetBlockIdx()) * tilingData->blockFactor;
    int64_t remain = tilingData->totalNum - blockOffset_;
    blockLength_ = remain > tilingData->blockFactor ? tilingData->blockFactor : remain;
    if (blockLength_ < 0) {
        blockLength_ = 0;
    }
    ubLength_ = tilingData->ubFactor;

    pipe.InitBuffer(inputQueueX, BUFFER_NUM, ubLength_ * sizeof(T));
    pipe.InitBuffer(outputQueueY, BUFFER_NUM, ubLength_ * sizeof(T));
    pipe.InitBuffer(xfBuf, ubLength_ * sizeof(float));
    pipe.InitBuffer(tmpBuf, ubLength_ * sizeof(float));
}

template <typename T>
__aicore__ inline void Gelu<T>::CopyIn(int64_t progress, int64_t currentNum)
{
    LocalTensor<T> xLocal = inputQueueX.AllocTensor<T>();

    DataCopyExtParams copyParams{1, static_cast<uint32_t>(currentNum * sizeof(T)), 0, 0, 0};
    DataCopyPadExtParams<T> padParams{false, 0, 0, 0};

    DataCopyPad(xLocal, inputGMX[blockOffset_ + progress], copyParams, padParams);

    inputQueueX.EnQue(xLocal);
}

template <typename T>
__aicore__ inline void Gelu<T>::Compute(int64_t currentNum)
{
    LocalTensor<T> xLocal = inputQueueX.DeQue<T>();
    LocalTensor<T> yLocal = outputQueueY.AllocTensor<T>();
    LocalTensor<float> xf = xfBuf.Get<float>();
    LocalTensor<float> tmp = tmpBuf.Get<float>();
    int32_t n = static_cast<int32_t>(currentNum);

    // 输入升 float（float 输入直接拷贝，half 输入做类型转换）
    if constexpr (sizeof(T) == sizeof(float)) {
        DataCopy(xf, xLocal.template ReinterpretCast<float>(), n);
    } else {
        Cast(xf, xLocal, RoundMode::CAST_NONE, n);
    }

    Mul(tmp, xf, xf, n);                              // x^2
    Mul(tmp, tmp, xf, n);                             // x^3
    Muls(tmp, tmp, 0.044715f, n);                     // 0.044715 * x^3
    Add(tmp, tmp, xf, n);                             // x + 0.044715 * x^3
    Muls(tmp, tmp, 0.7978845608028654f, n);           // sqrt(2/pi) * (...)
    Tanh(tmp, tmp, n);                                // tanh(...)
    Adds(tmp, tmp, 1.0f, n);                          // 1 + tanh(...)
    Mul(tmp, tmp, xf, n);                             // x * (1 + tanh(...))

    if constexpr (sizeof(T) == sizeof(float)) {
        Muls(yLocal.template ReinterpretCast<float>(), tmp, 0.5f, n);
    } else {
        Muls(tmp, tmp, 0.5f, n);
        Cast(yLocal, tmp, RoundMode::CAST_RINT, n);
    }

    outputQueueY.EnQue(yLocal);
    inputQueueX.FreeTensor(xLocal);
}

template <typename T>
__aicore__ inline void Gelu<T>::CopyOut(int64_t progress, int64_t currentNum)
{
    LocalTensor<T> yLocal = outputQueueY.DeQue<T>();

    DataCopyExtParams copyParams{1, static_cast<uint32_t>(currentNum * sizeof(T)), 0, 0, 0};
    DataCopyPad(outputGMY[blockOffset_ + progress], yLocal, copyParams);

    outputQueueY.FreeTensor(yLocal);
}

template <typename T>
__aicore__ inline void Gelu<T>::Process()
{
    int64_t loopCount = (blockLength_ + ubLength_ - 1) / ubLength_;
    for (int64_t i = 0; i < loopCount; ++i) {
        int64_t progress = i * ubLength_;
        int64_t currentNum = blockLength_ - progress > ubLength_ ? ubLength_ : blockLength_ - progress;
        CopyIn(progress, currentNum);
        Compute(currentNum);
        CopyOut(progress, currentNum);
    }
}

} // namespace NsGelu
#endif // GELU_H
