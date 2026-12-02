/*!
 * \file addcmul.h
 * \brief Addcmul 算子 kernel 类定义
 */

#ifndef ADDCMUL_H
#define ADDCMUL_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "addcmul_tiling_data.h"
#include "addcmul_tiling_key.h"

namespace NsAddcmul {

using namespace AscendC;

constexpr int32_t BUFFER_NUM = 2;
constexpr int64_t COPY_ALIGN_BYTES = 32;

template <typename T>
class Addcmul {
public:
    __aicore__ inline Addcmul() {};

    __aicore__ inline void Init(GM_ADDR input, GM_ADDR x1, GM_ADDR x2, GM_ADDR y, const AddcmulTilingData* tilingData);
    __aicore__ inline void Process();

private:
    __aicore__ inline void CopyIn(int64_t progress, int64_t currentNum);
    __aicore__ inline void CopyOut(int64_t progress, int64_t currentNum);
    __aicore__ inline void Compute(int64_t currentNum);

private:
    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueueInput;
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueueX1;
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueueX2;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outputQueueY;
    TBuf<TPosition::VECCALC> prodBuf;
    TBuf<TPosition::VECCALC> inFloatBuf;
    TBuf<TPosition::VECCALC> x2FloatBuf;

    GlobalTensor<T> inputGM;
    GlobalTensor<T> x1GM;
    GlobalTensor<T> x2GM;
    GlobalTensor<T> outputGMY;

    int64_t blockLength_ = 0;
    int64_t ubLength_ = 0;
    int64_t startOffset_ = 0;
    float value_ = 1.0f;
};

template <typename T>
__aicore__ inline void Addcmul<T>::Init(
    GM_ADDR input, GM_ADDR x1, GM_ADDR x2, GM_ADDR y, const AddcmulTilingData* tilingData)
{
    int64_t coreIdx = AscendC::GetBlockIdx();
    int64_t startOffset = coreIdx * tilingData->blockFactor;
    int64_t remain = tilingData->totalNum - startOffset;
    if (remain <= 0) {
        this->blockLength_ = 0;
        this->ubLength_ = 0;
        this->startOffset_ = 0;
        return;
    }
    this->blockLength_ = (remain < tilingData->blockFactor) ? remain : tilingData->blockFactor;
    this->ubLength_ = tilingData->ubFactor;
    this->startOffset_ = startOffset;
    this->value_ = tilingData->value;

    inputGM.SetGlobalBuffer((__gm__ T*)input + startOffset, this->blockLength_);
    x1GM.SetGlobalBuffer((__gm__ T*)x1 + startOffset, this->blockLength_);
    x2GM.SetGlobalBuffer((__gm__ T*)x2 + startOffset, this->blockLength_);
    outputGMY.SetGlobalBuffer((__gm__ T*)y + startOffset, this->blockLength_);

    uint32_t ubBytes = static_cast<uint32_t>(this->ubLength_ * static_cast<int64_t>(sizeof(T)));
    ubBytes = (ubBytes + static_cast<uint32_t>(COPY_ALIGN_BYTES) - 1U) & ~(static_cast<uint32_t>(COPY_ALIGN_BYTES) - 1U);
    uint32_t fp32Bytes = static_cast<uint32_t>(this->ubLength_ * static_cast<int64_t>(sizeof(float)));
    fp32Bytes = (fp32Bytes + static_cast<uint32_t>(COPY_ALIGN_BYTES) - 1U) & ~(static_cast<uint32_t>(COPY_ALIGN_BYTES) - 1U);
    pipe.InitBuffer(inputQueueInput, BUFFER_NUM, ubBytes);
    pipe.InitBuffer(inputQueueX1, BUFFER_NUM, ubBytes);
    pipe.InitBuffer(inputQueueX2, BUFFER_NUM, ubBytes);
    pipe.InitBuffer(outputQueueY, BUFFER_NUM, ubBytes);
    pipe.InitBuffer(prodBuf, fp32Bytes);
    if constexpr (sizeof(T) == 2) {
        pipe.InitBuffer(inFloatBuf, fp32Bytes);
        pipe.InitBuffer(x2FloatBuf, fp32Bytes);
    }
}

template <typename T>
__aicore__ inline void Addcmul<T>::CopyIn(int64_t progress, int64_t currentNum)
{
    LocalTensor<T> inLocal = inputQueueInput.AllocTensor<T>();
    LocalTensor<T> x1Local = inputQueueX1.AllocTensor<T>();
    LocalTensor<T> x2Local = inputQueueX2.AllocTensor<T>();

    int64_t offset = progress * this->ubLength_;
    constexpr int64_t alignElems = COPY_ALIGN_BYTES / static_cast<int64_t>(sizeof(T));
    bool aligned = ((currentNum % alignElems) == 0) && (((this->startOffset_ + offset) % alignElems) == 0);
    if (aligned) {
        DataCopy(inLocal, inputGM[offset], static_cast<uint32_t>(currentNum));
        DataCopy(x1Local, x1GM[offset], static_cast<uint32_t>(currentNum));
        DataCopy(x2Local, x2GM[offset], static_cast<uint32_t>(currentNum));
    } else {
        uint32_t copyBytes = static_cast<uint32_t>(currentNum * static_cast<int64_t>(sizeof(T)));
        uint32_t alignedBytes = (copyBytes + COPY_ALIGN_BYTES - 1U) & ~(static_cast<uint32_t>(COPY_ALIGN_BYTES) - 1U);
        uint8_t rightPad = static_cast<uint8_t>((alignedBytes - copyBytes) / sizeof(T));
        DataCopyExtParams copyParams{1, copyBytes, 0, 0, 0};
        DataCopyPadExtParams<T> padParams{true, 0, rightPad, static_cast<T>(0.0f)};
        DataCopyPad(inLocal, inputGM[offset], copyParams, padParams);
        DataCopyPad(x1Local, x1GM[offset], copyParams, padParams);
        DataCopyPad(x2Local, x2GM[offset], copyParams, padParams);
    }

    inputQueueInput.EnQue(inLocal);
    inputQueueX1.EnQue(x1Local);
    inputQueueX2.EnQue(x2Local);
}

template <typename T>
__aicore__ inline void Addcmul<T>::Compute(int64_t currentNum)
{
    LocalTensor<T> inLocal = inputQueueInput.DeQue<T>();
    LocalTensor<T> x1Local = inputQueueX1.DeQue<T>();
    LocalTensor<T> x2Local = inputQueueX2.DeQue<T>();
    LocalTensor<T> yLocal = outputQueueY.AllocTensor<T>();
    LocalTensor<float> prodLocal = prodBuf.Get<float>();

    int32_t calcNum = static_cast<int32_t>(currentNum);
    PipeBarrier<PIPE_V>();
    if constexpr (sizeof(T) == 2) {
        LocalTensor<float> inFloat = inFloatBuf.Get<float>();
        LocalTensor<float> x2Float = x2FloatBuf.Get<float>();
        Cast(prodLocal, x1Local, RoundMode::CAST_NONE, calcNum);
        Cast(x2Float, x2Local, RoundMode::CAST_NONE, calcNum);
        Cast(inFloat, inLocal, RoundMode::CAST_NONE, calcNum);
        PipeBarrier<PIPE_V>();

        Mul(prodLocal, prodLocal, x2Float, calcNum);
        PipeBarrier<PIPE_V>();
        Muls(prodLocal, prodLocal, this->value_, calcNum);
        PipeBarrier<PIPE_V>();
        Add(prodLocal, inFloat, prodLocal, calcNum);
        PipeBarrier<PIPE_V>();

        Cast(yLocal, prodLocal, RoundMode::CAST_RINT, calcNum);
        PipeBarrier<PIPE_V>();
    } else {
        Mul(prodLocal, x1Local, x2Local, calcNum);
        PipeBarrier<PIPE_V>();
        Muls(prodLocal, prodLocal, this->value_, calcNum);
        PipeBarrier<PIPE_V>();
        Add(yLocal, inLocal, prodLocal, calcNum);
        PipeBarrier<PIPE_V>();
    }

    outputQueueY.EnQue<T>(yLocal);
    inputQueueInput.FreeTensor(inLocal);
    inputQueueX1.FreeTensor(x1Local);
    inputQueueX2.FreeTensor(x2Local);
}

template <typename T>
__aicore__ inline void Addcmul<T>::CopyOut(int64_t progress, int64_t currentNum)
{
    LocalTensor<T> yLocal = outputQueueY.DeQue<T>();
    int64_t offset = progress * this->ubLength_;
    constexpr int64_t alignElems = COPY_ALIGN_BYTES / static_cast<int64_t>(sizeof(T));
    bool aligned = ((currentNum % alignElems) == 0) && (((this->startOffset_ + offset) % alignElems) == 0);
    if (aligned) {
        DataCopy(outputGMY[offset], yLocal, static_cast<uint32_t>(currentNum));
    } else {
        uint32_t copyBytes = static_cast<uint32_t>(currentNum * static_cast<int64_t>(sizeof(T)));
        DataCopyExtParams copyParams{1, copyBytes, 0, 0, 0};
        DataCopyPad(outputGMY[offset], yLocal, copyParams);
    }
    outputQueueY.FreeTensor(yLocal);
}

template <typename T>
__aicore__ inline void Addcmul<T>::Process()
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

} // namespace NsAddcmul
#endif // ADDCMUL_H
