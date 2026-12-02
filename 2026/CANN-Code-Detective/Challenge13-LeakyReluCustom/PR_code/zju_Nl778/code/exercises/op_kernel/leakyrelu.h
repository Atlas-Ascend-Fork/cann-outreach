/*!
 * \file leakyrelu.h
 * \brief Leakyrelu 算子 kernel 类定义
 */

#ifndef LEAKYRELU_H
#define LEAKYRELU_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "leakyrelu_tiling_data.h"
#include "leakyrelu_tiling_key.h"

namespace NsLeakyrelu {

using namespace AscendC;

constexpr int32_t BUFFER_NUM = 2;
constexpr int64_t COPY_ALIGN_BYTES = 32;

template <typename T>
class Leakyrelu {
public:
    __aicore__ inline Leakyrelu() {};

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, const LeakyreluTilingData* tilingData);
    __aicore__ inline void Process();

private:
    __aicore__ inline void CopyIn(int64_t progress, int64_t currentNum);
    __aicore__ inline void CopyOut(int64_t progress, int64_t currentNum);
    __aicore__ inline void Compute(int64_t currentNum);

private:
    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueueX;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outputQueueY;
    TBuf<TPosition::VECCALC> zeroBuf;
    TBuf<TPosition::VECCALC> posBuf;
    TBuf<TPosition::VECCALC> negBuf;
    TBuf<TPosition::VECCALC> xFloatBuf;

    GlobalTensor<T> inputGMX;
    GlobalTensor<T> outputGMY;

    int64_t blockLength_ = 0;
    int64_t ubLength_ = 0;
    float negativeSlope_ = 0.01f;
};

template <typename T>
__aicore__ inline void Leakyrelu<T>::Init(GM_ADDR x, GM_ADDR y, const LeakyreluTilingData* tilingData)
{
    int64_t coreIdx = AscendC::GetBlockIdx();
    int64_t startOffset = coreIdx * tilingData->blockFactor;
    int64_t remain = tilingData->totalNum - startOffset;
    if (remain <= 0) {
        this->blockLength_ = 0;
        this->ubLength_ = 0;
        return;
    }
    this->blockLength_ = (remain < tilingData->blockFactor) ? remain : tilingData->blockFactor;
    this->ubLength_ = tilingData->ubFactor;
    this->negativeSlope_ = tilingData->negativeSlope;

    inputGMX.SetGlobalBuffer((__gm__ T*)x + startOffset, this->blockLength_);
    outputGMY.SetGlobalBuffer((__gm__ T*)y + startOffset, this->blockLength_);

    uint32_t ubBytes = static_cast<uint32_t>(this->ubLength_ * static_cast<int64_t>(sizeof(T)));
    uint32_t fp32Bytes = static_cast<uint32_t>(this->ubLength_ * static_cast<int64_t>(sizeof(float)));
    pipe.InitBuffer(inputQueueX, BUFFER_NUM, ubBytes);
    pipe.InitBuffer(outputQueueY, BUFFER_NUM, ubBytes);
    pipe.InitBuffer(zeroBuf, fp32Bytes);
    pipe.InitBuffer(posBuf, fp32Bytes);
    pipe.InitBuffer(negBuf, fp32Bytes);
    if constexpr (sizeof(T) == 2) {
        pipe.InitBuffer(xFloatBuf, fp32Bytes);
    }
}

template <typename T>
__aicore__ inline void Leakyrelu<T>::CopyIn(int64_t progress, int64_t currentNum)
{
    LocalTensor<T> xLocal = inputQueueX.AllocTensor<T>();
    int64_t offset = progress * this->ubLength_;
    constexpr int64_t alignElems = COPY_ALIGN_BYTES / static_cast<int64_t>(sizeof(T));
    if ((currentNum % alignElems) == 0) {
        DataCopy(xLocal, inputGMX[offset], static_cast<uint32_t>(currentNum));
    } else {
        uint32_t copyBytes = static_cast<uint32_t>(currentNum * static_cast<int64_t>(sizeof(T)));
        uint32_t alignedBytes = (copyBytes + COPY_ALIGN_BYTES - 1U) & ~(static_cast<uint32_t>(COPY_ALIGN_BYTES) - 1U);
        uint8_t rightPad = static_cast<uint8_t>((alignedBytes - copyBytes) / sizeof(T));
        DataCopyExtParams copyParams{1, copyBytes, 0, 0, 0};
        DataCopyPadExtParams<T> padParams{true, 0, rightPad, static_cast<T>(0.0f)};
        DataCopyPad(xLocal, inputGMX[offset], copyParams, padParams);
    }
    inputQueueX.EnQue(xLocal);
}

template <typename T>
__aicore__ inline void Leakyrelu<T>::Compute(int64_t currentNum)
{
    LocalTensor<T> xLocal = inputQueueX.DeQue<T>();
    LocalTensor<T> yLocal = outputQueueY.AllocTensor<T>();
    LocalTensor<float> zeroLocal = zeroBuf.Get<float>();
    LocalTensor<float> posLocal = posBuf.Get<float>();
    LocalTensor<float> negLocal = negBuf.Get<float>();

    int32_t calcNum = static_cast<int32_t>(currentNum);
    PipeBarrier<PIPE_V>();
    Duplicate<float>(zeroLocal, 0.0f, calcNum);
    if constexpr (sizeof(T) == 2) {
        LocalTensor<float> xFloat = xFloatBuf.Get<float>();
        Cast(xFloat, xLocal, RoundMode::CAST_NONE, calcNum);
        PipeBarrier<PIPE_V>();

        Max(posLocal, xFloat, zeroLocal, calcNum);
        Min(negLocal, xFloat, zeroLocal, calcNum);
        PipeBarrier<PIPE_V>();

        Muls(negLocal, negLocal, this->negativeSlope_, calcNum);
        PipeBarrier<PIPE_V>();

        Add(posLocal, posLocal, negLocal, calcNum);
        PipeBarrier<PIPE_V>();

        Cast(yLocal, posLocal, RoundMode::CAST_RINT, calcNum);
        PipeBarrier<PIPE_V>();
    } else {
        PipeBarrier<PIPE_V>();
        Max(posLocal, xLocal, zeroLocal, calcNum);
        Min(negLocal, xLocal, zeroLocal, calcNum);
        PipeBarrier<PIPE_V>();

        Muls(negLocal, negLocal, this->negativeSlope_, calcNum);
        PipeBarrier<PIPE_V>();

        Add(yLocal, posLocal, negLocal, calcNum);
        PipeBarrier<PIPE_V>();
    }

    outputQueueY.EnQue<T>(yLocal);
    inputQueueX.FreeTensor(xLocal);
}

template <typename T>
__aicore__ inline void Leakyrelu<T>::CopyOut(int64_t progress, int64_t currentNum)
{
    LocalTensor<T> yLocal = outputQueueY.DeQue<T>();
    int64_t offset = progress * this->ubLength_;
    constexpr int64_t alignElems = COPY_ALIGN_BYTES / static_cast<int64_t>(sizeof(T));
    if ((currentNum % alignElems) == 0) {
        DataCopy(outputGMY[offset], yLocal, static_cast<uint32_t>(currentNum));
    } else {
        uint32_t copyBytes = static_cast<uint32_t>(currentNum * static_cast<int64_t>(sizeof(T)));
        DataCopyExtParams copyParams{1, copyBytes, 0, 0, 0};
        DataCopyPad(outputGMY[offset], yLocal, copyParams);
    }
    outputQueueY.FreeTensor(yLocal);
}

template <typename T>
__aicore__ inline void Leakyrelu<T>::Process()
{
    if (this->blockLength_ <= 0 || this->ubLength_ <= 0) {
        return;
    }
    int64_t loopCount = (this->blockLength_ + this->ubLength_ - 1) / this->ubLength_;
    for (int64_t i = 0; i < loopCount; i++) {
        int64_t remain = this->blockLength_ - i * this->ubLength_;
        int64_t currentNum = (remain < this->ubLength_) ? remain : this->ubLength_;
        CopyIn(i, currentNum);
        Compute(currentNum);
        CopyOut(i, currentNum);
    }
}

} // namespace NsLeakyrelu
#endif // LEAKYRELU_H
