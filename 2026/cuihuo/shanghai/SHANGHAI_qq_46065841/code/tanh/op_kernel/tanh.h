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
    TBuf<QuePosition::VECCALC> fp32Input;
    TBuf<QuePosition::VECCALC> fp32WorkA;
    TBuf<QuePosition::VECCALC> fp32WorkB;
    TBuf<QuePosition::VECCALC> signMask;

    GlobalTensor<T> inputGMX;
    GlobalTensor<T> outputGMY;

    int64_t blockLength_ = 0;
    int64_t ubLength_ = 0;
};

template <typename T>
__aicore__ inline void Tanh<T>::Init(GM_ADDR x, GM_ADDR y, const TanhTilingData* tilingData)
{
    const int64_t start = static_cast<int64_t>(GetBlockIdx()) * tilingData->blockFactor;
    if (start >= tilingData->totalNum) {
        return;
    }
    const int64_t remaining = tilingData->totalNum - start;
    blockLength_ = remaining < tilingData->blockFactor ? remaining : tilingData->blockFactor;
    ubLength_ = tilingData->ubFactor;
    inputGMX.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x) + start, blockLength_);
    outputGMY.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(y) + start, blockLength_);
    pipe.InitBuffer(inputQueueX, BUFFER_NUM, ubLength_ * sizeof(T));
    pipe.InitBuffer(outputQueueY, BUFFER_NUM, ubLength_ * sizeof(T));
    pipe.InitBuffer(fp32Input, ubLength_ * sizeof(float));
    pipe.InitBuffer(fp32WorkA, ubLength_ * sizeof(float));
    pipe.InitBuffer(fp32WorkB, ubLength_ * sizeof(float));
    pipe.InitBuffer(signMask, ((ubLength_ + 255) / 256) * 32);
}

template <typename T>
__aicore__ inline void Tanh<T>::CopyIn(int64_t progress, int64_t currentNum)
{
    LocalTensor<T> localX = inputQueueX.AllocTensor<T>();
    DataCopyExtParams copy{1, static_cast<uint32_t>(currentNum * sizeof(T)), 0, 0, 0};
    DataCopyPadExtParams<T> padding{false, 0, 0, static_cast<T>(0)};
    DataCopyPad(localX, inputGMX[progress], copy, padding);
    inputQueueX.EnQue(localX);
}

template <typename T>
__aicore__ inline void Tanh<T>::Compute(int64_t currentNum)
{
    LocalTensor<T> localX = inputQueueX.DeQue<T>();
    LocalTensor<T> localY = outputQueueY.AllocTensor<T>();
    LocalTensor<float> x = fp32Input.Get<float>();
    LocalTensor<float> a = fp32WorkA.Get<float>();
    LocalTensor<float> b = fp32WorkB.Get<float>();
    LocalTensor<uint8_t> mask = signMask.Get<uint8_t>();

    // CompareScalar requires complete 256-byte FP32 vectors.
    constexpr int32_t vectorElements = 256 / sizeof(float);
    const int32_t count = static_cast<int32_t>(currentNum);
    const int32_t vectorCount = ((count + vectorElements - 1) / vectorElements) * vectorElements;
    if (vectorCount != count) {
        Duplicate(x, 0.0f, vectorCount);
        PipeBarrier<PIPE_V>();
    }
    if constexpr (sizeof(T) == sizeof(half)) {
        Cast(x, localX, RoundMode::CAST_NONE, count);
    } else {
        Adds(x, localX, 0.0f, count);
    }
    PipeBarrier<PIPE_V>();

    // tanh(x) = sign(x) * (1 - z) / (1 + z), z = exp(-2 * abs(x)).
    CompareScalar(mask, x, 0.0f, CMPMODE::LT, vectorCount);
    Abs(a, x, vectorCount);
    PipeBarrier<PIPE_V>();
    Muls(b, a, -2.0f, vectorCount);
    PipeBarrier<PIPE_V>();
    Exp(a, b, vectorCount);
    PipeBarrier<PIPE_V>();
    Muls(b, a, -1.0f, vectorCount);
    PipeBarrier<PIPE_V>();
    Adds(b, b, 1.0f, vectorCount);
    Adds(a, a, 1.0f, vectorCount);
    PipeBarrier<PIPE_V>();
    Div(x, b, a, vectorCount);
    PipeBarrier<PIPE_V>();
    Muls(b, x, -1.0f, vectorCount);
    PipeBarrier<PIPE_V>();
    if constexpr (sizeof(T) == sizeof(half)) {
        Select(a, mask, b, x, SELMODE::VSEL_TENSOR_TENSOR_MODE, vectorCount);
        PipeBarrier<PIPE_V>();
        Cast(localY, a, RoundMode::CAST_RINT, count);
    } else {
        Select(localY, mask, b, x, SELMODE::VSEL_TENSOR_TENSOR_MODE, vectorCount);
    }
    outputQueueY.EnQue(localY);
    inputQueueX.FreeTensor(localX);
}

template <typename T>
__aicore__ inline void Tanh<T>::CopyOut(int64_t progress, int64_t currentNum)
{
    LocalTensor<T> localY = outputQueueY.DeQue<T>();
    DataCopyExtParams copy{1, static_cast<uint32_t>(currentNum * sizeof(T)), 0, 0, 0};
    DataCopyPad(outputGMY[progress], localY, copy);
    outputQueueY.FreeTensor(localY);
}

template <typename T>
__aicore__ inline void Tanh<T>::Process()
{
    for (int64_t offset = 0; offset < blockLength_; offset += ubLength_) {
        const int64_t remaining = blockLength_ - offset;
        const int64_t count = remaining < ubLength_ ? remaining : ubLength_;
        CopyIn(offset, count);
        Compute(count);
        CopyOut(offset, count);
    }
}

} // namespace NsTanh
#endif // TANH_H
