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

template <typename T>
class Gelu {
public:
    __aicore__ inline Gelu(){};

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, const GeluTilingData* tilingData);
    __aicore__ inline void Process();

private:
    __aicore__ inline void CopyIn(int64_t offset, int32_t currentNum);
    __aicore__ inline void CopyOut(int64_t offset, int32_t currentNum);
    __aicore__ inline void Compute(int32_t currentNum);
    __aicore__ inline void ComputeGelu(
        const LocalTensor<float>& xLocal, const LocalTensor<float>& tmpLocal, int32_t currentNum);

private:
    GlobalTensor<T> inputGMX;
    GlobalTensor<T> outputGMY;

    int64_t blockLength_ = 0;
    int64_t ubLength_ = 0;
};

template <typename T>
__aicore__ inline void Gelu<T>::Init(GM_ADDR x, GM_ADDR y, const GeluTilingData* tilingData)
{
    int64_t blockIdx = static_cast<int64_t>(GetBlockIdx());
    int64_t gmOffset = blockIdx * tilingData->blockFactor;
    int64_t remain = tilingData->totalNum - gmOffset;
    if (remain > 0) {
        blockLength_ = (remain < tilingData->blockFactor) ? remain : tilingData->blockFactor;
    }
    ubLength_ = (tilingData->ubFactor > 0) ? tilingData->ubFactor : blockLength_;

    inputGMX.SetGlobalBuffer((__gm__ T*)x + gmOffset, blockLength_);
    outputGMY.SetGlobalBuffer((__gm__ T*)y + gmOffset, blockLength_);
}

template <typename T>
__aicore__ inline void Gelu<T>::CopyIn(int64_t offset, int32_t currentNum)
{
    LocalTensor<T> local(TPosition::VECCALC, 0, static_cast<uint32_t>(ubLength_));
    if ((static_cast<uint64_t>(currentNum) * sizeof(T)) % 32 == 0) {
        DataCopy(local, inputGMX[offset], currentNum);
    } else {
        DataCopyExtParams copyParams{1, static_cast<uint32_t>(currentNum * sizeof(T)), 0, 0, 0};
        DataCopyPadExtParams<T> padParams{false, 0, 0, 0};
        DataCopyPad(local, inputGMX[offset], copyParams, padParams);
    }
}

template <typename T>
__aicore__ inline void Gelu<T>::ComputeGelu(
    const LocalTensor<float>& xLocal, const LocalTensor<float>& tmpLocal, int32_t currentNum)
{
    // y = x / (1 + exp(-2 * k * (x + b * x^3)))
    //   = x / (1 + exp(A * x + C * x^3))
    // A = -2 * sqrt(2 / pi), C = -2 * sqrt(2 / pi) * 0.044715
    constexpr float A = -1.5957691216057308f;
    constexpr float C = -0.07135481627260025f;

    Mul(tmpLocal, xLocal, xLocal, currentNum);
    PipeBarrier<PIPE_V>();
    Muls(tmpLocal, tmpLocal, C, currentNum);
    PipeBarrier<PIPE_V>();
    Adds(tmpLocal, tmpLocal, A, currentNum);
    PipeBarrier<PIPE_V>();
    Mul(tmpLocal, tmpLocal, xLocal, currentNum);
    PipeBarrier<PIPE_V>();
    Exp(tmpLocal, tmpLocal, currentNum);
    PipeBarrier<PIPE_V>();
    Adds(tmpLocal, tmpLocal, 1.0f, currentNum);
    PipeBarrier<PIPE_V>();
    Div(xLocal, xLocal, tmpLocal, currentNum);
}

template <typename T>
__aicore__ inline void Gelu<T>::Compute(int32_t currentNum)
{
    uint32_t ubLen = static_cast<uint32_t>(ubLength_);
    if constexpr (sizeof(T) == 2) {
        LocalTensor<half> inLocal(TPosition::VECCALC, 0, ubLen);
        LocalTensor<float> xLocal(TPosition::VECCALC, ubLen * sizeof(half), ubLen);
        LocalTensor<float> tmpLocal(TPosition::VECCALC, ubLen * sizeof(half) + ubLen * sizeof(float), ubLen);
        Cast(xLocal, inLocal, RoundMode::CAST_NONE, static_cast<uint32_t>(currentNum));
        PipeBarrier<PIPE_V>();
        ComputeGelu(xLocal, tmpLocal, currentNum);
        PipeBarrier<PIPE_V>();
        Cast(inLocal, xLocal, RoundMode::CAST_NONE, static_cast<uint32_t>(currentNum));
    } else {
        LocalTensor<float> xLocal(TPosition::VECCALC, 0, ubLen);
        LocalTensor<float> tmpLocal(TPosition::VECCALC, ubLen * sizeof(float), ubLen);
        ComputeGelu(xLocal, tmpLocal, currentNum);
    }
}

template <typename T>
__aicore__ inline void Gelu<T>::CopyOut(int64_t offset, int32_t currentNum)
{
    LocalTensor<T> local(TPosition::VECCALC, 0, static_cast<uint32_t>(ubLength_));
    if ((static_cast<uint64_t>(currentNum) * sizeof(T)) % 32 == 0) {
        DataCopy(outputGMY[offset], local, currentNum);
    } else {
        DataCopyExtParams copyParams{1, static_cast<uint32_t>(currentNum * sizeof(T)), 0, 0, 0};
        DataCopyPad(outputGMY[offset], local, copyParams);
    }
}

template <typename T>
__aicore__ inline void Gelu<T>::Process()
{
    if (blockLength_ <= 0) {
        return;
    }
    for (int64_t offset = 0; offset < blockLength_; offset += ubLength_) {
        int64_t remain = blockLength_ - offset;
        int32_t currentNum = static_cast<int32_t>((remain < ubLength_) ? remain : ubLength_);
        CopyIn(offset, currentNum);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        Compute(currentNum);
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        CopyOut(offset, currentNum);
        if (offset + currentNum < blockLength_) {
            SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
            WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
        }
    }
}

} // namespace NsGelu
#endif // GELU_H
