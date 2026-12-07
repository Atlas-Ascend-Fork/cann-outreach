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
    __aicore__ inline void CopyIn(int64_t offset, int64_t currentNum);
    __aicore__ inline void Compute(int64_t currentNum);
    __aicore__ inline void CopyOut(int64_t offset, int64_t currentNum);

private:
    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueueX;
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueueY;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outputQueueZ;
    TBuf<QuePosition::VECCALC> tempBuf0;
    TBuf<QuePosition::VECCALC> tempBuf1;
    TBuf<QuePosition::VECCALC> tempBuf2;

    GlobalTensor<T> inputGMX;
    GlobalTensor<T> inputGMY;
    GlobalTensor<T> outputGMZ;

    int64_t blockLength_ = 0;
    int64_t ubLength_ = 0;
};

template <typename T>
__aicore__ inline void Logaddexp<T>::Init(GM_ADDR x, GM_ADDR y, GM_ADDR z, const LogaddexpTilingData* tilingData)
{
    int64_t blockIdx = GetBlockIdx();
    int64_t blockFactor = tilingData->blockFactor;
    ubLength_ = tilingData->ubFactor;

    int64_t gmOffset = blockIdx * blockFactor;
    int64_t remain = tilingData->totalNum - gmOffset;
    blockLength_ = remain < blockFactor ? remain : blockFactor;
    if (blockLength_ < 0) {
        blockLength_ = 0;
    }
    if (blockLength_ == 0 || ubLength_ <= 0) {
        return;
    }

    inputGMX.SetGlobalBuffer((__gm__ T*)x + gmOffset, blockLength_);
    inputGMY.SetGlobalBuffer((__gm__ T*)y + gmOffset, blockLength_);
    outputGMZ.SetGlobalBuffer((__gm__ T*)z + gmOffset, blockLength_);

    pipe.InitBuffer(inputQueueX, BUFFER_NUM, ubLength_ * sizeof(T));
    pipe.InitBuffer(inputQueueY, BUFFER_NUM, ubLength_ * sizeof(T));
    pipe.InitBuffer(outputQueueZ, BUFFER_NUM, ubLength_ * sizeof(T));

    if constexpr (sizeof(T) == sizeof(half)) {
        pipe.InitBuffer(tempBuf0, ubLength_ * sizeof(float));
        pipe.InitBuffer(tempBuf1, ubLength_ * sizeof(float));
        pipe.InitBuffer(tempBuf2, ubLength_ * sizeof(float));
    } else {
        pipe.InitBuffer(tempBuf0, ubLength_ * sizeof(T));
    }
}

template <typename T>
__aicore__ inline void Logaddexp<T>::CopyIn(int64_t offset, int64_t currentNum)
{
    LocalTensor<T> xLocal = inputQueueX.AllocTensor<T>();
    LocalTensor<T> yLocal = inputQueueY.AllocTensor<T>();

    DataCopyExtParams copyParams(1, static_cast<uint32_t>(currentNum * sizeof(T)), 0, 0, 0);
    DataCopyPadExtParams<T> padParams(false, 0, 0, 0);
    DataCopyPad(xLocal, inputGMX[offset], copyParams, padParams);
    DataCopyPad(yLocal, inputGMY[offset], copyParams, padParams);

    inputQueueX.EnQue(xLocal);
    inputQueueY.EnQue(yLocal);
}

template <typename T>
__aicore__ inline void Logaddexp<T>::Compute(int64_t currentNum)
{
    LocalTensor<T> xLocal = inputQueueX.DeQue<T>();
    LocalTensor<T> yLocal = inputQueueY.DeQue<T>();
    LocalTensor<T> zLocal = outputQueueZ.AllocTensor<T>();
    uint32_t count = static_cast<uint32_t>(currentNum);

    if constexpr (sizeof(T) == sizeof(half)) {
        LocalTensor<float> fx = tempBuf0.Get<float>();
        LocalTensor<float> fy = tempBuf1.Get<float>();
        LocalTensor<float> ft = tempBuf2.Get<float>();

        Cast(fx, xLocal, RoundMode::CAST_NONE, count);
        Cast(fy, yLocal, RoundMode::CAST_NONE, count);

        // ft = |x - y|
        Sub(ft, fx, fy, count);
        Abs(ft, ft, count);
        // fx = max(x, y)
        Max(fx, fx, fy, count);
        // ft = ln(1 + exp(-|x - y|))
        Muls(ft, ft, -1.0f, count);
        Exp(ft, ft, count);
        Adds(ft, ft, 1.0f, count);
        Log(ft, ft, count);
        // z = max(x, y) + ln(1 + exp(-|x - y|))
        Add(fx, fx, ft, count);
        Cast(zLocal, fx, RoundMode::CAST_RINT, count);
    } else {
        LocalTensor<T> t = tempBuf0.Get<T>();

        Max(zLocal, xLocal, yLocal, count);
        Sub(t, xLocal, yLocal, count);
        Abs(t, t, count);
        Muls(t, t, static_cast<T>(-1), count);
        Exp(t, t, count);
        Adds(t, t, static_cast<T>(1), count);
        Log(t, t, count);
        Add(zLocal, zLocal, t, count);
    }

    inputQueueX.FreeTensor(xLocal);
    inputQueueY.FreeTensor(yLocal);
    outputQueueZ.EnQue(zLocal);
}

template <typename T>
__aicore__ inline void Logaddexp<T>::CopyOut(int64_t offset, int64_t currentNum)
{
    LocalTensor<T> zLocal = outputQueueZ.DeQue<T>();
    DataCopyExtParams copyParams(1, static_cast<uint32_t>(currentNum * sizeof(T)), 0, 0, 0);
    DataCopyPad(outputGMZ[offset], zLocal, copyParams);
    outputQueueZ.FreeTensor(zLocal);
}

template <typename T>
__aicore__ inline void Logaddexp<T>::Process()
{
    if (blockLength_ <= 0 || ubLength_ <= 0) {
        return;
    }
    int64_t offset = 0;
    while (offset < blockLength_) {
        int64_t currentNum = blockLength_ - offset;
        if (currentNum > ubLength_) {
            currentNum = ubLength_;
        }
        CopyIn(offset, currentNum);
        Compute(currentNum);
        CopyOut(offset, currentNum);
        offset += currentNum;
    }
}

} // namespace NsLogaddexp
#endif // LOGADDEXP_H