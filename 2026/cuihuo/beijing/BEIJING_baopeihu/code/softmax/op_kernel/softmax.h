/*!
 * \file softmax.h
 * \brief Softmax 算子 kernel 类定义
 */

#ifndef SOFTMAX_H
#define SOFTMAX_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "softmax_tiling_data.h"
#include "softmax_tiling_key.h"

namespace NsSoftmax {

using namespace AscendC;
using Bf16 = bfloat16_t;

template <typename T>
class Softmax {
public:
    __aicore__ inline Softmax(){};

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, const SoftmaxTilingData* tilingData);
    __aicore__ inline void Process();

private:
    // dim 为最后一维：每个归一化向量在 GM 中连续
    __aicore__ inline void ProcessContiguous();
    // dim 非最后一维：向量元素间隔 innerDim，使用标量搬移兜底
    __aicore__ inline void ProcessStrided();
    // 对 xLocal 中的 count 个 float 原地完成减最大值、exp、归一化
    __aicore__ inline void ComputeSoftmax(const LocalTensor<float>& xLocal, int64_t count);

private:
    TPipe pipe_;
    TBuf<TPosition::VECCALC> dataBuf_;
    TBuf<TPosition::VECCALC> floatBuf_;
    TBuf<TPosition::VECCALC> reduceBuf_;
    TBuf<TPosition::VECCALC> scalarBuf_;

    GlobalTensor<T> inputGMX_;
    GlobalTensor<T> outputGMY_;

    int64_t axisLen_ = 0;
    int64_t innerDim_ = 1;
    int64_t vecNum_ = 0;
    int64_t vecStart_ = 0;
    int64_t vecEnd_ = 0;
};

template <typename T>
__aicore__ inline void Softmax<T>::Init(GM_ADDR x, GM_ADDR y, const SoftmaxTilingData* tilingData)
{
    inputGMX_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x));
    outputGMY_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(y));

    axisLen_ = tilingData->axisLen;
    innerDim_ = (tilingData->innerDim > 0) ? tilingData->innerDim : 1;
    vecNum_ = tilingData->vecNum;

    int64_t blockFactor = (tilingData->blockFactor > 0) ? tilingData->blockFactor : 1;
    int64_t blockIdx = static_cast<int64_t>(GetBlockIdx());
    vecStart_ = blockIdx * blockFactor;
    vecEnd_ = vecStart_ + blockFactor;
    if (vecStart_ > vecNum_) {
        vecStart_ = vecNum_;
    }
    if (vecEnd_ > vecNum_) {
        vecEnd_ = vecNum_;
    }

    if (axisLen_ <= 0 || vecStart_ >= vecEnd_) {
        return;
    }

    int64_t dataBytes = ((axisLen_ * static_cast<int64_t>(sizeof(T))) + 31) / 32 * 32;
    int64_t floatBytes = ((axisLen_ * static_cast<int64_t>(sizeof(float))) + 31) / 32 * 32;
    pipe_.InitBuffer(dataBuf_, dataBytes);
    if constexpr (!std::is_same<T, float>::value) {
        pipe_.InitBuffer(floatBuf_, floatBytes);
    }
    pipe_.InitBuffer(reduceBuf_, floatBytes);
    pipe_.InitBuffer(scalarBuf_, 32);
}

template <typename T>
__aicore__ inline void Softmax<T>::Process()
{
    if (axisLen_ <= 0 || vecStart_ >= vecEnd_) {
        return;
    }
    if (innerDim_ == 1) {
        ProcessContiguous();
    } else {
        ProcessStrided();
    }
}

template <typename T>
__aicore__ inline void Softmax<T>::ProcessContiguous()
{
    LocalTensor<T> dataLocal = dataBuf_.template Get<T>();
    LocalTensor<float> xLocal;
    if constexpr (std::is_same<T, float>::value) {
        xLocal = dataBuf_.template Get<float>();
    } else {
        xLocal = floatBuf_.template Get<float>();
    }

    DataCopyExtParams copyParams{1, static_cast<uint32_t>(axisLen_ * static_cast<int64_t>(sizeof(T))), 0, 0, 0};
    DataCopyPadExtParams<T> padParams{true, 0, 0, static_cast<T>(0)};
    int32_t count = static_cast<int32_t>(axisLen_);

    for (int64_t vec = vecStart_; vec < vecEnd_; ++vec) {
        int64_t offset = vec * axisLen_;
        DataCopyPad(dataLocal, inputGMX_[offset], copyParams, padParams);
        PipeBarrier<PIPE_ALL>();

        if constexpr (!std::is_same<T, float>::value) {
            Cast(xLocal, dataLocal, RoundMode::CAST_NONE, count);
            PipeBarrier<PIPE_V>();
        }

        ComputeSoftmax(xLocal, axisLen_);

        if constexpr (!std::is_same<T, float>::value) {
            RoundMode outMode = std::is_same<T, bfloat16_t>::value ? RoundMode::CAST_RINT : RoundMode::CAST_NONE;
            Cast(dataLocal, xLocal, outMode, count);
            PipeBarrier<PIPE_V>();
        }

        PipeBarrier<PIPE_ALL>();
        DataCopyPad(outputGMY_[offset], dataLocal, copyParams);
        PipeBarrier<PIPE_ALL>();
    }
}

template <typename T>
__aicore__ inline void Softmax<T>::ProcessStrided()
{
    LocalTensor<T> dataLocal = dataBuf_.template Get<T>();
    LocalTensor<float> xLocal;
    if constexpr (std::is_same<T, float>::value) {
        xLocal = dataBuf_.template Get<float>();
    } else {
        xLocal = floatBuf_.template Get<float>();
    }
    int32_t count = static_cast<int32_t>(axisLen_);

    for (int64_t vec = vecStart_; vec < vecEnd_; ++vec) {
        int64_t outerIdx = vec / innerDim_;
        int64_t innerIdx = vec - outerIdx * innerDim_;
        int64_t base = (outerIdx * axisLen_) * innerDim_ + innerIdx;

        for (int64_t i = 0; i < axisLen_; ++i) {
            dataLocal.SetValue(static_cast<uint32_t>(i),
                inputGMX_.GetValue(static_cast<uint64_t>(base + i * innerDim_)));
        }
        PipeBarrier<PIPE_ALL>();

        if constexpr (!std::is_same<T, float>::value) {
            Cast(xLocal, dataLocal, RoundMode::CAST_NONE, count);
            PipeBarrier<PIPE_V>();
        }

        ComputeSoftmax(xLocal, axisLen_);

        if constexpr (!std::is_same<T, float>::value) {
            RoundMode outMode = std::is_same<T, bfloat16_t>::value ? RoundMode::CAST_RINT : RoundMode::CAST_NONE;
            Cast(dataLocal, xLocal, outMode, count);
            PipeBarrier<PIPE_V>();
        }

        PipeBarrier<PIPE_ALL>();
        for (int64_t i = 0; i < axisLen_; ++i) {
            outputGMY_.SetValue(static_cast<uint64_t>(base + i * innerDim_),
                dataLocal.GetValue(static_cast<uint32_t>(i)));
        }
    }
}

template <typename T>
__aicore__ inline void Softmax<T>::ComputeSoftmax(const LocalTensor<float>& xLocal, int64_t count)
{
    LocalTensor<float> reduceLocal = reduceBuf_.template Get<float>();
    LocalTensor<float> scalarLocal = scalarBuf_.template Get<float>();
    int32_t calCount = static_cast<int32_t>(count);

    ReduceMax<float>(scalarLocal, xLocal, reduceLocal, calCount);
    PipeBarrier<PIPE_ALL>();
    float maxValue = scalarLocal.GetValue(0);
    PipeBarrier<PIPE_ALL>();

    Adds(xLocal, xLocal, -maxValue, calCount);
    Exp(xLocal, xLocal, calCount);

    ReduceSum<float>(scalarLocal, xLocal, reduceLocal, calCount);
    PipeBarrier<PIPE_ALL>();
    float sumValue = scalarLocal.GetValue(0);
    PipeBarrier<PIPE_ALL>();

    float invSum = 1.0f / sumValue;
    Muls(xLocal, xLocal, invSum, calCount);
}

} // namespace NsSoftmax
#endif // SOFTMAX_H
