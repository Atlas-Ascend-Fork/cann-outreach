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
    __aicore__ inline void CopyOut(int64_t offset, int64_t currentNum);
    __aicore__ inline void Compute(int64_t currentNum);

private:
    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueueX;
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueueY;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outputQueueZ;
    TBuf<TPosition::VECCALC> maxBuf;

    GlobalTensor<T> inputGMX;
    GlobalTensor<T> inputGMY;
    GlobalTensor<T> outputGMZ;

    int64_t blockLength_ = 0;
    int64_t ubLength_ = 0;
};

template <typename T>
__aicore__ inline void Logaddexp<T>::Init(GM_ADDR x, GM_ADDR y, GM_ADDR z,
                                          const LogaddexpTilingData* tilingData)
{
    blockLength_ = tilingData->blockFactor;
    ubLength_ = tilingData->ubFactor;
    int64_t totalNum = tilingData->totalNum;

    int64_t start = static_cast<int64_t>(GetBlockIdx()) * blockLength_;
    if (blockLength_ <= 0 || ubLength_ <= 0 || start >= totalNum) {
        blockLength_ = 0;
        return;
    }
    if (start + blockLength_ > totalNum) {
        blockLength_ = totalNum - start;
    }

    inputGMX.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x) + start, blockLength_);
    inputGMY.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(y) + start, blockLength_);
    outputGMZ.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(z) + start, blockLength_);

    pipe.InitBuffer(inputQueueX, BUFFER_NUM, static_cast<uint32_t>(ubLength_) * sizeof(T));
    pipe.InitBuffer(inputQueueY, BUFFER_NUM, static_cast<uint32_t>(ubLength_) * sizeof(T));
    pipe.InitBuffer(outputQueueZ, BUFFER_NUM, static_cast<uint32_t>(ubLength_) * sizeof(T));
    pipe.InitBuffer(maxBuf, static_cast<uint32_t>(ubLength_) * sizeof(T));
}

template <typename T>
__aicore__ inline void Logaddexp<T>::CopyIn(int64_t offset, int64_t currentNum)
{
    LocalTensor<T> xLocal = inputQueueX.AllocTensor<T>();
    LocalTensor<T> yLocal = inputQueueY.AllocTensor<T>();

    DataCopyExtParams copyParams{1, static_cast<uint32_t>(currentNum * sizeof(T)), 0, 0, 0};
    DataCopyPadExtParams<T> padParams{false, 0, 0, 0};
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
    LocalTensor<T> maxLocal = maxBuf.Get<T>();

    int32_t count = static_cast<int32_t>(currentNum);

    // m = max(x, y); d = |x - y|
    Max(maxLocal, xLocal, yLocal, count);
    PipeBarrier<PIPE_V>();
    Sub(xLocal, xLocal, yLocal, count);
    PipeBarrier<PIPE_V>();
    Abs(xLocal, xLocal, count);
    PipeBarrier<PIPE_V>();
    // z = m + ln(1 + exp(-d))
    Muls(xLocal, xLocal, static_cast<T>(-1), count);
    PipeBarrier<PIPE_V>();
    Exp(xLocal, xLocal, count);
    PipeBarrier<PIPE_V>();
    Adds(xLocal, xLocal, static_cast<T>(1), count);
    PipeBarrier<PIPE_V>();
    Ln(xLocal, xLocal, count);
    PipeBarrier<PIPE_V>();
    Add(zLocal, maxLocal, xLocal, count);
    PipeBarrier<PIPE_V>();

    inputQueueX.FreeTensor(xLocal);
    inputQueueY.FreeTensor(yLocal);
    outputQueueZ.EnQue(zLocal);
}

template <typename T>
__aicore__ inline void Logaddexp<T>::CopyOut(int64_t offset, int64_t currentNum)
{
    LocalTensor<T> zLocal = outputQueueZ.DeQue<T>();
    DataCopyExtParams copyParams{1, static_cast<uint32_t>(currentNum * sizeof(T)), 0, 0, 0};
    DataCopyPad(outputGMZ[offset], zLocal, copyParams);
    outputQueueZ.FreeTensor(zLocal);
}

template <typename T>
__aicore__ inline void Logaddexp<T>::Process()
{
    if (blockLength_ <= 0) {
        return;
    }
    for (int64_t offset = 0; offset < blockLength_; offset += ubLength_) {
        int64_t currentNum = blockLength_ - offset < ubLength_ ? blockLength_ - offset : ubLength_;
        CopyIn(offset, currentNum);
        Compute(currentNum);
        CopyOut(offset, currentNum);
    }
}

} // namespace NsLogaddexp
#endif // LOGADDEXP_H
