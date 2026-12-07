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
    int64_t totalNum = tilingData->totalNum;
    int64_t blockFactor = tilingData->blockFactor;
    int64_t blockIdx = GetBlockIdx();
    int64_t offset = blockIdx * blockFactor;

    blockLength_ = 0;
    if (offset < totalNum) {
        blockLength_ = totalNum - offset;
        if (blockLength_ > blockFactor) {
            blockLength_ = blockFactor;
        }
    }
    ubLength_ = tilingData->ubFactor;
    if (ubLength_ <= 0) {
        ubLength_ = 1;
    }

    int64_t gmLength = blockLength_ > 0 ? blockLength_ : 1;
    inputGMX.SetGlobalBuffer((__gm__ T*)x + offset, gmLength);
    inputGMY.SetGlobalBuffer((__gm__ T*)y + offset, gmLength);
    outputGMZ.SetGlobalBuffer((__gm__ T*)z + offset, gmLength);

    pipe.InitBuffer(inputQueueX, BUFFER_NUM, ubLength_ * static_cast<int64_t>(sizeof(T)));
    pipe.InitBuffer(inputQueueY, BUFFER_NUM, ubLength_ * static_cast<int64_t>(sizeof(T)));
    pipe.InitBuffer(outputQueueZ, BUFFER_NUM, ubLength_ * static_cast<int64_t>(sizeof(T)));
}

// 32 字节对齐的整块走 DataCopy（吞吐高、延迟低），仅尾块用 DataCopyPad
template <typename T>
__aicore__ inline void Logaddexp<T>::CopyIn(int64_t progress, int64_t currentNum)
{
    LocalTensor<T> xLocal = inputQueueX.AllocTensor<T>();
    LocalTensor<T> yLocal = inputQueueY.AllocTensor<T>();

    int64_t byteCount = currentNum * static_cast<int64_t>(sizeof(T));
    if (byteCount % 32 == 0) {
        DataCopyParams copyParams{1, static_cast<uint16_t>(byteCount / 32), 0, 0};
        DataCopy(xLocal, inputGMX[progress * ubLength_], copyParams);
        DataCopy(yLocal, inputGMY[progress * ubLength_], copyParams);
    } else {
        DataCopyExtParams copyParams{1, static_cast<uint32_t>(byteCount), 0, 0, 0};
        DataCopyPadExtParams<T> padParams;
        DataCopyPad(xLocal, inputGMX[progress * ubLength_], copyParams, padParams);
        DataCopyPad(yLocal, inputGMY[progress * ubLength_], copyParams, padParams);
    }

    inputQueueX.EnQue<T>(xLocal);
    inputQueueY.EnQue<T>(yLocal);
}

template <typename T>
__aicore__ inline void Logaddexp<T>::Compute(int64_t currentNum)
{
    LocalTensor<T> xLocal = inputQueueX.DeQue<T>();
    LocalTensor<T> yLocal = inputQueueY.DeQue<T>();
    LocalTensor<T> zLocal = outputQueueZ.AllocTensor<T>();
    int32_t count = static_cast<int32_t>(currentNum);

    // 数值稳定形式: z = max(x, y) + ln(1 + exp(min(x, y) - max(x, y)))
    // min - max <= 0，exp 不会上溢
    Max(zLocal, xLocal, yLocal, count);
    Min(yLocal, xLocal, yLocal, count);
    Sub(yLocal, yLocal, zLocal, count);
    Exp(yLocal, yLocal, count);
    Adds(yLocal, yLocal, static_cast<T>(1.0f), count);
    Ln(yLocal, yLocal, count);
    Add(zLocal, zLocal, yLocal, count);

    inputQueueX.FreeTensor(xLocal);
    inputQueueY.FreeTensor(yLocal);
    outputQueueZ.EnQue<T>(zLocal);
}

template <typename T>
__aicore__ inline void Logaddexp<T>::CopyOut(int64_t progress, int64_t currentNum)
{
    LocalTensor<T> zLocal = outputQueueZ.DeQue<T>();

    int64_t byteCount = currentNum * static_cast<int64_t>(sizeof(T));
    if (byteCount % 32 == 0) {
        DataCopyParams copyParams{1, static_cast<uint16_t>(byteCount / 32), 0, 0};
        DataCopy(outputGMZ[progress * ubLength_], zLocal, copyParams);
    } else {
        DataCopyExtParams copyParams{1, static_cast<uint32_t>(byteCount), 0, 0, 0};
        DataCopyPad(outputGMZ[progress * ubLength_], zLocal, copyParams);
    }

    outputQueueZ.FreeTensor(zLocal);
}

template <typename T>
__aicore__ inline void Logaddexp<T>::Process()
{
    if (blockLength_ <= 0) {
        return;
    }
    int64_t loopCount = (blockLength_ + ubLength_ - 1) / ubLength_;
    for (int64_t i = 0; i < loopCount; i++) {
        int64_t currentNum = blockLength_ - i * ubLength_;
        if (currentNum > ubLength_) {
            currentNum = ubLength_;
        }
        CopyIn(i, currentNum);
        Compute(currentNum);
        CopyOut(i, currentNum);
    }
}

} // namespace NsLogaddexp
#endif // LOGADDEXP_H