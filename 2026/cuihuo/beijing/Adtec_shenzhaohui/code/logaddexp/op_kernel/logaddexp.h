/*!
 * \file logaddexp.h
 * \brief Logaddexp 算子 kernel 类定义
 *
 * 数值稳定实现（逐元素，不做广播）：
 *   m = max(x, y)
 *   z = m + ln(1 + exp(-|x - y|))
 * |x-y| >= 0，因此 exp 不会上溢，ln(1+t) 也不会因 1+t 接近 1 而损失到超出精度要求。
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
    TQue<QuePosition::VECOUT, BUFFER_NUM> outputQueueZ;

    GlobalTensor<T> inputGMX;
    GlobalTensor<T> inputGMY;
    GlobalTensor<T> outputGMZ;

    int64_t blockLength_ = 0;
    int64_t ubLength_ = 0;
};

template <typename T>
__aicore__ inline void Logaddexp<T>::Init(GM_ADDR x, GM_ADDR y, GM_ADDR z, const LogaddexpTilingData* tilingData)
{
    ubLength_ = tilingData->ubFactor;
    if (ubLength_ <= 0) {
        ubLength_ = 1;
    }

    const int64_t totalNum = tilingData->totalNum;
    const int64_t offset = static_cast<int64_t>(GetBlockIdx()) * tilingData->blockFactor;
    int64_t currentBlockLength = tilingData->blockFactor;
    if (offset >= totalNum) {
        currentBlockLength = 0;
    } else if (offset + currentBlockLength > totalNum) {
        currentBlockLength = totalNum - offset;
    }
    blockLength_ = currentBlockLength;

    const int64_t validOffset = offset < totalNum ? offset : totalNum;
    inputGMX.SetGlobalBuffer((__gm__ T*)x + validOffset, blockLength_);
    inputGMY.SetGlobalBuffer((__gm__ T*)y + validOffset, blockLength_);
    outputGMZ.SetGlobalBuffer((__gm__ T*)z + validOffset, blockLength_);

    const uint32_t ubBytes = static_cast<uint32_t>(ubLength_ * static_cast<int64_t>(sizeof(T)));
    pipe.InitBuffer(inputQueueX, BUFFER_NUM, ubBytes);
    pipe.InitBuffer(inputQueueY, BUFFER_NUM, ubBytes);
    pipe.InitBuffer(outputQueueZ, BUFFER_NUM, ubBytes);
}

template <typename T>
__aicore__ inline void Logaddexp<T>::CopyIn(int64_t progress, int64_t currentNum)
{
    const int64_t offset = progress * ubLength_;
    LocalTensor<T> xLocal = inputQueueX.AllocTensor<T>();
    LocalTensor<T> yLocal = inputQueueY.AllocTensor<T>();

    DataCopyExtParams copyParams{1, static_cast<uint32_t>(currentNum * static_cast<int64_t>(sizeof(T))), 0, 0, 0};
    DataCopyPadExtParams<T> padParams{false, 0, 0, static_cast<T>(0)};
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

    const int32_t count = static_cast<int32_t>(currentNum);

    // z = max(x, y)
    Max(zLocal, xLocal, yLocal, count);
    PipeBarrier<PIPE_V>();

    // x = -|x - y|（复用输入 x 的 UB 缓冲）
    Sub(xLocal, xLocal, yLocal, count);
    PipeBarrier<PIPE_V>();
    Abs(xLocal, xLocal, count);
    PipeBarrier<PIPE_V>();
    Muls(xLocal, xLocal, static_cast<T>(-1), count);
    PipeBarrier<PIPE_V>();

    // x = ln(1 + exp(-|x - y|))
    Exp(xLocal, xLocal, count);
    PipeBarrier<PIPE_V>();
    Adds(xLocal, xLocal, static_cast<T>(1), count);
    PipeBarrier<PIPE_V>();
    Ln(xLocal, xLocal, count);
    PipeBarrier<PIPE_V>();

    // z = max + ln(1 + exp(-|x - y|))
    Add(zLocal, zLocal, xLocal, count);

    inputQueueX.FreeTensor(xLocal);
    inputQueueY.FreeTensor(yLocal);
    outputQueueZ.EnQue<T>(zLocal);
}

template <typename T>
__aicore__ inline void Logaddexp<T>::CopyOut(int64_t progress, int64_t currentNum)
{
    LocalTensor<T> zLocal = outputQueueZ.DeQue<T>();
    DataCopyExtParams copyParams{1, static_cast<uint32_t>(currentNum * static_cast<int64_t>(sizeof(T))), 0, 0, 0};
    DataCopyPad(outputGMZ[progress * ubLength_], zLocal, copyParams);
    outputQueueZ.FreeTensor(zLocal);
}

template <typename T>
__aicore__ inline void Logaddexp<T>::Process()
{
    if (blockLength_ <= 0) {
        return;
    }
    const int64_t loopCount = (blockLength_ + ubLength_ - 1) / ubLength_;
    for (int64_t i = 0; i < loopCount; ++i) {
        const int64_t currentNum = (i + 1 == loopCount) ? (blockLength_ - i * ubLength_) : ubLength_;
        CopyIn(i, currentNum);
        Compute(currentNum);
        CopyOut(i, currentNum);
    }
}

} // namespace NsLogaddexp
#endif // LOGADDEXP_H