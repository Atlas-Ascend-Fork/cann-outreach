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
    TBuf<QuePosition::VECCALC> polyBuf, gateBuf, castBuf;
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueueX;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outputQueueY;

    GlobalTensor<T> inputGMX;
    GlobalTensor<T> outputGMY;

    int64_t blockLength_ = 0;
    int64_t ubLength_ = 0;
};

template <typename T>
__aicore__ inline void Gelu<T>::Init(GM_ADDR x, GM_ADDR y, const GeluTilingData* tilingData)
{
    const int64_t offset = GetBlockIdx() * tilingData->blockFactor;
    const int64_t left = tilingData->totalNum - offset;
    blockLength_ = left < tilingData->blockFactor ? left : tilingData->blockFactor;
    if (blockLength_ <= 0 || tilingData->ubFactor <= 0) {
        return;
    }
    // 单核测试也按小块搬运，避免把整个输入同时放进 UB。
    ubLength_ = tilingData->ubFactor < 1024 ? tilingData->ubFactor : 1024;
    inputGMX.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x) + offset, blockLength_);
    outputGMY.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(y) + offset, blockLength_);
    pipe.InitBuffer(inputQueueX, BUFFER_NUM, ubLength_ * sizeof(T));
    pipe.InitBuffer(outputQueueY, BUFFER_NUM, ubLength_ * sizeof(T));
    pipe.InitBuffer(polyBuf, ubLength_ * sizeof(float));
    pipe.InitBuffer(gateBuf, ubLength_ * sizeof(float));
    if constexpr (sizeof(T) == sizeof(half)) {
        pipe.InitBuffer(castBuf, ubLength_ * sizeof(float));
    }
}

template <typename T>
__aicore__ inline void Gelu<T>::CopyIn(int64_t progress, int64_t currentNum)
{
    auto x = inputQueueX.AllocTensor<T>();
    DataCopy(x, inputGMX[progress * ubLength_], static_cast<uint32_t>(currentNum));
    inputQueueX.EnQue(x);
}

template <typename T>
__aicore__ inline void Gelu<T>::Compute(int64_t currentNum)
{
    const uint32_t count = static_cast<uint32_t>(currentNum);
    auto x = inputQueueX.DeQue<T>();
    auto y = outputQueueY.AllocTensor<T>();
    auto poly = polyBuf.Get<float>();
    auto gate = gateBuf.Get<float>();
    LocalTensor<float> src;
    if constexpr (sizeof(T) == sizeof(half)) {
        src = castBuf.Get<float>();
        Cast(src, x, RoundMode::CAST_NONE, count);
    } else {
        src = x;
    }
    // 保留输入用于最后的门控乘法，三次项使用 FP32。
    Mul(poly, src, src, count);
    Mul(poly, poly, src, count);
    Duplicate(gate, 0.044715f, count);
    Mul(poly, poly, gate, count);
    Add(poly, poly, src, count);
    Duplicate(gate, 0.7978845608f, count);
    Mul(poly, poly, gate, count);
    Tanh(gate, poly, count);
    Duplicate(poly, 1.0f, count);
    Add(gate, gate, poly, count);
    Mul(gate, gate, src, count);
    if constexpr (sizeof(T) == sizeof(half)) {
        Muls(poly, gate, 0.5f, count);
        Cast(y, poly, RoundMode::CAST_RINT, count);
    } else {
        Muls(y, gate, 0.5f, count);
    }
    outputQueueY.EnQue(y);
    inputQueueX.FreeTensor(x);
}

template <typename T>
__aicore__ inline void Gelu<T>::CopyOut(int64_t progress, int64_t currentNum)
{
    auto y = outputQueueY.DeQue<T>();
    DataCopy(outputGMY[progress * ubLength_], y, static_cast<uint32_t>(currentNum));
    outputQueueY.FreeTensor(y);
}

template <typename T>
__aicore__ inline void Gelu<T>::Process()
{
    if (ubLength_ <= 0) {
        return;
    }
    for (int64_t i = 0; i * ubLength_ < blockLength_; ++i) {
        const int64_t left = blockLength_ - i * ubLength_;
        const int64_t current = left < ubLength_ ? left : ubLength_;
        CopyIn(i, current);
        Compute(current);
        CopyOut(i, current);
    }
}

} // namespace NsGelu
#endif // GELU_H
