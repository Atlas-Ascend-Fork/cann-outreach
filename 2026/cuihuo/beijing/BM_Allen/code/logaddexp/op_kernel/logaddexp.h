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
constexpr int64_t COPY_ALIGN_BYTES = 32;
constexpr int64_t COMPUTE_ALIGN_BYTES = 256;

template <typename T>
class Logaddexp {
public:
    __aicore__ inline Logaddexp(){};

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, GM_ADDR z, const LogaddexpTilingData* tilingData);
    __aicore__ inline void Process();

private:
    __aicore__ inline void CopyIn(int64_t offset, int64_t currentNum, bool isTail);
    __aicore__ inline void CopyOut(int64_t offset, int64_t currentNum, bool isTail);
    __aicore__ inline void ComputeStable(
        const LocalTensor<float>& dst,
        const LocalTensor<float>& srcX,
        const LocalTensor<float>& srcY,
        const LocalTensor<float>& tmp0,
        const LocalTensor<float>& tmp1,
        int64_t count);
    __aicore__ inline void Compute(int64_t alignedNum);

private:
    static constexpr int64_t ALIGN_ELEM = COMPUTE_ALIGN_BYTES / sizeof(T);

    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueueX;
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueueY;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outputQueueZ;

    TBuf<TPosition::VECCALC> tmpBuf0;
    TBuf<TPosition::VECCALC> tmpBuf1;
    TBuf<TPosition::VECCALC> castBufX;
    TBuf<TPosition::VECCALC> castBufY;
    TBuf<TPosition::VECCALC> castBufZ;

    GlobalTensor<T> inputGMX;
    GlobalTensor<T> inputGMY;
    GlobalTensor<T> outputGMZ;

    int64_t blockOffset_ = 0;
    int64_t blockLength_ = 0;
    int64_t ubFactor_ = 1;
    int64_t totalNum_ = 0;
};

template <typename T>
__aicore__ inline void Logaddexp<T>::Init(GM_ADDR x, GM_ADDR y, GM_ADDR z, const LogaddexpTilingData* tilingData)
{
    totalNum_ = tilingData->totalNum;
    ubFactor_ = tilingData->ubFactor;
    if (ubFactor_ <= 0) {
        ubFactor_ = 1;
    }

    int64_t blockIdx = static_cast<int64_t>(GetBlockIdx());
    blockOffset_ = blockIdx * tilingData->blockFactor;
    int64_t remain = totalNum_ - blockOffset_;
    if (remain <= 0) {
        blockLength_ = 0;
        return;
    }
    blockLength_ = remain < tilingData->blockFactor ? remain : tilingData->blockFactor;
    if (blockLength_ <= 0) {
        return;
    }

    inputGMX.SetGlobalBuffer((__gm__ T*)x, totalNum_);
    inputGMY.SetGlobalBuffer((__gm__ T*)y, totalNum_);
    outputGMZ.SetGlobalBuffer((__gm__ T*)z, totalNum_);

    pipe.InitBuffer(inputQueueX, BUFFER_NUM, ubFactor_ * sizeof(T));
    pipe.InitBuffer(inputQueueY, BUFFER_NUM, ubFactor_ * sizeof(T));
    pipe.InitBuffer(outputQueueZ, BUFFER_NUM, ubFactor_ * sizeof(T));
    pipe.InitBuffer(tmpBuf0, ubFactor_ * sizeof(float));
    pipe.InitBuffer(tmpBuf1, ubFactor_ * sizeof(float));

    if constexpr (sizeof(T) != sizeof(float)) {
        pipe.InitBuffer(castBufX, ubFactor_ * sizeof(float));
        pipe.InitBuffer(castBufY, ubFactor_ * sizeof(float));
        pipe.InitBuffer(castBufZ, ubFactor_ * sizeof(float));
    }
}

template <typename T>
__aicore__ inline void Logaddexp<T>::CopyIn(int64_t offset, int64_t currentNum, bool isTail)
{
    LocalTensor<T> x = inputQueueX.AllocTensor<T>();
    LocalTensor<T> y = inputQueueY.AllocTensor<T>();

    int64_t byteCount = currentNum * static_cast<int64_t>(sizeof(T));
    if (isTail || (byteCount % COPY_ALIGN_BYTES) != 0) {
        DataCopyExtParams copyParams{1, static_cast<uint32_t>(byteCount), 0, 0, 0};
        DataCopyPadExtParams<T> padParams{false, 0, 0, 0};
        DataCopyPad(x, inputGMX[offset], copyParams, padParams);
        DataCopyPad(y, inputGMY[offset], copyParams, padParams);
    } else {
        DataCopyParams copyParams{
            1, static_cast<uint16_t>(byteCount / COPY_ALIGN_BYTES), 0, 0};
        DataCopy(x, inputGMX[offset], copyParams);
        DataCopy(y, inputGMY[offset], copyParams);
    }

    inputQueueX.EnQue(x);
    inputQueueY.EnQue(y);
}

template <typename T>
__aicore__ inline void Logaddexp<T>::CopyOut(int64_t offset, int64_t currentNum, bool isTail)
{
    LocalTensor<T> z = outputQueueZ.DeQue<T>();

    int64_t byteCount = currentNum * static_cast<int64_t>(sizeof(T));
    if (isTail || (byteCount % COPY_ALIGN_BYTES) != 0) {
        DataCopyExtParams copyParams{1, static_cast<uint32_t>(byteCount), 0, 0, 0};
        DataCopyPad(outputGMZ[offset], z, copyParams);
    } else {
        DataCopyParams copyParams{
            1, static_cast<uint16_t>(byteCount / COPY_ALIGN_BYTES), 0, 0};
        DataCopy(outputGMZ[offset], z, copyParams);
    }

    outputQueueZ.FreeTensor(z);
}

template <typename T>
__aicore__ inline void Logaddexp<T>::ComputeStable(
    const LocalTensor<float>& dst,
    const LocalTensor<float>& srcX,
    const LocalTensor<float>& srcY,
    const LocalTensor<float>& tmp0,
    const LocalTensor<float>& tmp1,
    int64_t count)
{
    Sub(tmp0, srcX, srcY, count);
    Abs(tmp1, tmp0, count);
    Muls(tmp0, tmp1, -1.0f, count);
    Exp(tmp1, tmp0, count);
    Adds(tmp0, tmp1, 1.0f, count);
    Ln(tmp1, tmp0, count);
    Max(dst, srcX, srcY, count);
    Add(dst, dst, tmp1, count);
}

template <typename T>
__aicore__ inline void Logaddexp<T>::Compute(int64_t alignedNum)
{
    LocalTensor<T> x = inputQueueX.DeQue<T>();
    LocalTensor<T> y = inputQueueY.DeQue<T>();
    LocalTensor<T> z = outputQueueZ.AllocTensor<T>();

    LocalTensor<float> tmp0 = tmpBuf0.Get<float>();
    LocalTensor<float> tmp1 = tmpBuf1.Get<float>();

    if constexpr (sizeof(T) == sizeof(float)) {
        ComputeStable(z, x, y, tmp0, tmp1, alignedNum);
    } else {
        LocalTensor<float> fx = castBufX.Get<float>();
        LocalTensor<float> fy = castBufY.Get<float>();
        LocalTensor<float> fz = castBufZ.Get<float>();
        Cast(fx, x, RoundMode::CAST_NONE, alignedNum);
        Cast(fy, y, RoundMode::CAST_NONE, alignedNum);
        ComputeStable(fz, fx, fy, tmp0, tmp1, alignedNum);
        Cast(z, fz, RoundMode::CAST_RINT, alignedNum);
    }

    outputQueueZ.EnQue(z);
    inputQueueX.FreeTensor(x);
    inputQueueY.FreeTensor(y);
}

template <typename T>
__aicore__ inline void Logaddexp<T>::Process()
{
    if (blockLength_ <= 0) {
        return;
    }

    for (int64_t offset = 0; offset < blockLength_; offset += ubFactor_) {
        int64_t currentNum = blockLength_ - offset;
        if (currentNum > ubFactor_) {
            currentNum = ubFactor_;
        }

        int64_t alignedNum = (currentNum + ALIGN_ELEM - 1) / ALIGN_ELEM * ALIGN_ELEM;
        if (alignedNum > ubFactor_) {
            alignedNum = ubFactor_;
        }

        bool isTail = currentNum < ubFactor_;
        int64_t globalOffset = blockOffset_ + offset;
        CopyIn(globalOffset, currentNum, isTail);
        Compute(alignedNum);
        CopyOut(globalOffset, currentNum, isTail);
    }
}

} // namespace NsLogaddexp
#endif // LOGADDEXP_H
