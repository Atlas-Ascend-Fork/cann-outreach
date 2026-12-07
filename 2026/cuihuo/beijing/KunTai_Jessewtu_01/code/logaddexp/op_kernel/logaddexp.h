/*!
 * \file logaddexp.h
 * \brief Logaddexp 算子 kernel 类定义
 */

#ifndef LOGADDEXP_H
#define LOGADDEXP_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "logaddexp_tiling_data.h"
#include "logaddexp_tiling_key.h"

namespace NsLogaddexp {

using namespace AscendC;

constexpr int32_t BUFFER_NUM = 2;

template <typename T>
class Logaddexp {
public:
    __aicore__ inline Logaddexp(){};

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, GM_ADDR z, const LogaddexpTilingData* tilingData);
    __aicore__ inline void Process();

private:
    __aicore__ inline void CopyIn(int64_t progress, int64_t currentNum);
    __aicore__ inline void CopyOut(int64_t progress, int64_t currentNum);
    __aicore__ inline void Compute(int64_t currentNum);

private:
    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueueX;
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueueY;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outputQueueY;
    TBuf<TPosition::VECCALC> tmpBuf_;

    GlobalTensor<T> inputGMX;
    GlobalTensor<T> inputGMY;
    GlobalTensor<T> outputGMY;

    int64_t blockLength_ = 0;
    int64_t ubLength_ = 0;
};

template <typename T>
__aicore__ inline void Logaddexp<T>::Init(GM_ADDR x, GM_ADDR y, GM_ADDR z, const LogaddexpTilingData* tilingData)
{
    int64_t blockIdx = AscendC::GetBlockIdx();
    int64_t remainderLength = tilingData->totalNum - tilingData->blockFactor * blockIdx;
    blockLength_ = (remainderLength > tilingData->blockFactor) ? tilingData->blockFactor : remainderLength;
    ubLength_ = tilingData->ubFactor;
    int64_t gmOffset = tilingData->blockFactor * blockIdx;

    inputGMX.SetGlobalBuffer((__gm__ T*)x + gmOffset, blockLength_);
    inputGMY.SetGlobalBuffer((__gm__ T*)y + gmOffset, blockLength_);
    outputGMY.SetGlobalBuffer((__gm__ T*)z + gmOffset, blockLength_);

    pipe.InitBuffer(inputQueueX, BUFFER_NUM, ubLength_ * sizeof(T));
    pipe.InitBuffer(inputQueueY, BUFFER_NUM, ubLength_ * sizeof(T));
    pipe.InitBuffer(outputQueueY, BUFFER_NUM, ubLength_ * sizeof(T));
    // half/bf16 走 float 中间计算，额外申请 3 块 float 临时缓冲
    if constexpr (!IsSameType<T, float>::value) {
        pipe.InitBuffer(tmpBuf_, 3 * ubLength_ * sizeof(float));
    }
}

template <typename T>
__aicore__ inline void Logaddexp<T>::CopyIn(int64_t progress, int64_t currentNum)
{
    LocalTensor<T> xLocal = inputQueueX.template AllocTensor<T>();
    LocalTensor<T> yLocal = inputQueueY.template AllocTensor<T>();
    DataCopyExtParams copyParams;
    copyParams.blockCount = 1;
    copyParams.blockLen = currentNum * sizeof(T);
    copyParams.srcStride = 0;
    copyParams.dstStride = 0;
    copyParams.rsv = 0;
    DataCopyPad(xLocal, inputGMX[progress * ubLength_], copyParams, {false, 0, 0, static_cast<T>(0)});
    DataCopyPad(yLocal, inputGMY[progress * ubLength_], copyParams, {false, 0, 0, static_cast<T>(0)});
    inputQueueX.EnQue(xLocal);
    inputQueueY.EnQue(yLocal);
}

template <typename T>
__aicore__ inline void Logaddexp<T>::Compute(int64_t currentNum)
{
    LocalTensor<T> xLocal = inputQueueX.template DeQue<T>();
    LocalTensor<T> yLocal = inputQueueY.template DeQue<T>();
    LocalTensor<T> zLocal = outputQueueY.template AllocTensor<T>();

    // 数值稳定形式: z = max(x, y) + ln(1 + exp(-|x - y|))
    if constexpr (IsSameType<T, float>::value) {
        Max(zLocal, xLocal, yLocal, currentNum);
        Sub(xLocal, xLocal, yLocal, currentNum);
        Abs(xLocal, xLocal, currentNum);
        Muls(xLocal, xLocal, static_cast<float>(-1.0f), currentNum);
        Exp(xLocal, xLocal, currentNum);
        Adds(xLocal, xLocal, static_cast<float>(1.0f), currentNum);
        Ln(xLocal, xLocal, currentNum);
        Add(zLocal, zLocal, xLocal, currentNum);
    } else {
        LocalTensor<float> fx = tmpBuf_.template Get<float>();
        LocalTensor<float> fy = fx[static_cast<uint32_t>(ubLength_)];
        LocalTensor<float> ft = fx[static_cast<uint32_t>(2 * ubLength_)];
        Cast(fx, xLocal, RoundMode::CAST_NONE, currentNum);
        Cast(fy, yLocal, RoundMode::CAST_NONE, currentNum);
        Max(ft, fx, fy, currentNum);
        Sub(fx, fx, fy, currentNum);
        Abs(fx, fx, currentNum);
        Muls(fx, fx, static_cast<float>(-1.0f), currentNum);
        Exp(fx, fx, currentNum);
        Adds(fx, fx, static_cast<float>(1.0f), currentNum);
        Ln(fx, fx, currentNum);
        Add(ft, ft, fx, currentNum);
        Cast(zLocal, ft, RoundMode::CAST_RINT, currentNum);
    }

    outputQueueY.EnQue(zLocal);
    inputQueueX.FreeTensor(xLocal);
    inputQueueY.FreeTensor(yLocal);
}

template <typename T>
__aicore__ inline void Logaddexp<T>::CopyOut(int64_t progress, int64_t currentNum)
{
    LocalTensor<T> zLocal = outputQueueY.template DeQue<T>();
    DataCopyExtParams copyParams;
    copyParams.blockCount = 1;
    copyParams.blockLen = currentNum * sizeof(T);
    copyParams.srcStride = 0;
    copyParams.dstStride = 0;
    copyParams.rsv = 0;
    DataCopyPad(outputGMY[progress * ubLength_], zLocal, copyParams);
    outputQueueY.FreeTensor(zLocal);
}

template <typename T>
__aicore__ inline void Logaddexp<T>::Process()
{
    if (blockLength_ <= 0 || ubLength_ <= 0) {
        return;
    }
    int64_t loopCount = (blockLength_ + ubLength_ - 1) / ubLength_;
    for (int64_t i = 0; i < loopCount; i++) {
        int64_t currentNum = (i == (loopCount - 1)) ? (blockLength_ - ubLength_ * i) : ubLength_;
        CopyIn(i, currentNum);
        Compute(currentNum);
        CopyOut(i, currentNum);
    }
}

} // namespace NsLogaddexp
#endif // LOGADDEXP_H
