/*!
 * \file gelu.h
 * \brief Gelu 算子 kernel 类定义
 *
 * 计算公式（tanh 近似）：y = 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
 */

#ifndef GELU_H
#define GELU_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "adv_api/math/tanh.h"
#include "gelu_tiling_data.h"
#include "gelu_tiling_key.h"

namespace NsGelu {

using namespace AscendC;

constexpr int32_t BUFFER_NUM = 1;
constexpr float GELU_K = 0.7978845608028654f;
constexpr float GELU_B = 0.044715f;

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
    __aicore__ inline void ComputeGeluFp32(const LocalTensor<float>& dst, const LocalTensor<float>& src, int64_t currentNum);

private:
    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueueX;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outputQueueY;
    TBuf<TPosition::VECCALC> tmpABuf;
    TBuf<TPosition::VECCALC> tmpBBuf;
    TBuf<TPosition::VECCALC> tanhTmpBuf;
    TBuf<TPosition::VECCALC> fp32BufX;
    TBuf<TPosition::VECCALC> fp32BufY;

    GlobalTensor<T> inputGMX;
    GlobalTensor<T> outputGMY;

    int64_t blockLength_ = 0;
    int64_t ubLength_ = 0;
};

template <typename T>
__aicore__ inline void Gelu<T>::Init(GM_ADDR x, GM_ADDR y, const GeluTilingData* tilingData)
{
    this->blockLength_ = static_cast<int64_t>(tilingData->blockFactor);
    this->ubLength_ = static_cast<int64_t>(tilingData->ubFactor);
    int64_t totalNum = static_cast<int64_t>(tilingData->totalNum);
    int64_t offset = this->blockLength_ * static_cast<int64_t>(AscendC::GetBlockIdx());
    int64_t remain = totalNum - offset;
    if (remain < 0) {
        remain = 0;
    }
    if (this->blockLength_ > remain) {
        this->blockLength_ = remain;
    }
    if (this->blockLength_ <= 0) {
        this->blockLength_ = 0;
        this->ubLength_ = 0;
        return;
    }
    if (this->ubLength_ <= 0 || this->ubLength_ > this->blockLength_) {
        this->ubLength_ = this->blockLength_;
    }

    inputGMX.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x) + offset, this->blockLength_);
    outputGMY.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(y) + offset, this->blockLength_);

    pipe.InitBuffer(tmpABuf, static_cast<uint32_t>(this->ubLength_ * static_cast<int64_t>(sizeof(float))));
    pipe.InitBuffer(tmpBBuf, static_cast<uint32_t>(this->ubLength_ * static_cast<int64_t>(sizeof(float))));
    pipe.InitBuffer(tanhTmpBuf, static_cast<uint32_t>(this->ubLength_ * static_cast<int64_t>(sizeof(float))));
    if constexpr (sizeof(T) == 2) {
        pipe.InitBuffer(fp32BufX, static_cast<uint32_t>(this->ubLength_ * static_cast<int64_t>(sizeof(float))));
        pipe.InitBuffer(fp32BufY, static_cast<uint32_t>(this->ubLength_ * static_cast<int64_t>(sizeof(float))));
    }
    pipe.InitBuffer(inputQueueX, BUFFER_NUM, static_cast<uint32_t>(this->ubLength_ * static_cast<int64_t>(sizeof(T))));
    pipe.InitBuffer(outputQueueY, BUFFER_NUM, static_cast<uint32_t>(this->ubLength_ * static_cast<int64_t>(sizeof(T))));
}

template <typename T>
__aicore__ inline void Gelu<T>::CopyIn(int64_t progress, int64_t currentNum)
{
    LocalTensor<T> xLocal = inputQueueX.AllocTensor<T>();
    DataCopyExtParams copyParams{1, static_cast<uint32_t>(currentNum * static_cast<int64_t>(sizeof(T))), 0, 0, 0};
    DataCopyPadExtParams<T> padParams{false, 0, 0, 0};
    DataCopyPad(xLocal, inputGMX[progress * this->ubLength_], copyParams, padParams);
    inputQueueX.EnQue(xLocal);
}

template <typename T>
__aicore__ inline void Gelu<T>::ComputeGeluFp32(const LocalTensor<float>& dst, const LocalTensor<float>& src, int64_t currentNum)
{
    LocalTensor<float> tmpA = tmpABuf.Get<float>();
    LocalTensor<float> tmpB = tmpBBuf.Get<float>();
    uint32_t calCount = static_cast<uint32_t>(currentNum);

    Mul(tmpA, src, src, calCount);
    PipeBarrier<PIPE_V>();
    Mul(tmpA, tmpA, src, calCount);
    PipeBarrier<PIPE_V>();
    Muls(tmpA, tmpA, GELU_B, calCount);
    PipeBarrier<PIPE_V>();
    Add(tmpA, src, tmpA, calCount);
    PipeBarrier<PIPE_V>();
    Muls(tmpA, tmpA, GELU_K, calCount);
    PipeBarrier<PIPE_V>();
    LocalTensor<uint8_t> tanhTmp = tanhTmpBuf.Get<uint8_t>();
    Tanh(tmpB, tmpA, tanhTmp, calCount);
    PipeBarrier<PIPE_V>();
    Adds(tmpB, tmpB, 1.0f, calCount);
    PipeBarrier<PIPE_V>();
    Mul(tmpB, src, tmpB, calCount);
    PipeBarrier<PIPE_V>();
    Muls(dst, tmpB, 0.5f, calCount);
}

template <typename T>
__aicore__ inline void Gelu<T>::Compute(int64_t currentNum)
{
    LocalTensor<T> xLocal = inputQueueX.DeQue<T>();
    LocalTensor<T> yLocal = outputQueueY.AllocTensor<T>();
    if constexpr (sizeof(T) == 2) {
        LocalTensor<float> xFp32 = fp32BufX.Get<float>();
        LocalTensor<float> yFp32 = fp32BufY.Get<float>();
        Cast(xFp32, xLocal, RoundMode::CAST_NONE, static_cast<uint32_t>(currentNum));
        PipeBarrier<PIPE_V>();
        ComputeGeluFp32(yFp32, xFp32, currentNum);
        PipeBarrier<PIPE_V>();
        Cast(yLocal, yFp32, RoundMode::CAST_RINT, static_cast<uint32_t>(currentNum));
    } else {
        ComputeGeluFp32(yLocal, xLocal, currentNum);
    }
    outputQueueY.EnQue<T>(yLocal);
    inputQueueX.FreeTensor(xLocal);
}

template <typename T>
__aicore__ inline void Gelu<T>::CopyOut(int64_t progress, int64_t currentNum)
{
    LocalTensor<T> yLocal = outputQueueY.DeQue<T>();
    DataCopyExtParams copyParams{1, static_cast<uint32_t>(currentNum * static_cast<int64_t>(sizeof(T))), 0, 0, 0};
    DataCopyPad(outputGMY[progress * this->ubLength_], yLocal, copyParams);
    outputQueueY.FreeTensor(yLocal);
}

template <typename T>
__aicore__ inline void Gelu<T>::Process()
{
    if (this->blockLength_ <= 0 || this->ubLength_ <= 0) {
        return;
    }
    int64_t loopCount = this->blockLength_ / this->ubLength_;
    for (int64_t i = 0; i < loopCount; i++) {
        CopyIn(i, this->ubLength_);
        Compute(this->ubLength_);
        CopyOut(i, this->ubLength_);
    }
    int64_t tailNum = this->blockLength_ - loopCount * this->ubLength_;
    if (tailNum > 0) {
        CopyIn(loopCount, tailNum);
        Compute(tailNum);
        CopyOut(loopCount, tailNum);
    }
}

} // namespace NsGelu
#endif // GELU_H
