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

    int64_t totalNum_ = 0;
    int64_t blockOffset_ = 0;
    int64_t blockLength_ = 0;
    int64_t ubLength_ = 0;
};

template <typename T>
__aicore__ inline void Logaddexp<T>::Init(GM_ADDR x, GM_ADDR y, GM_ADDR z, const LogaddexpTilingData* tilingData)
{
    totalNum_ = tilingData->totalNum;
    ubLength_ = tilingData->ubFactor;
    blockOffset_ = static_cast<int64_t>(GetBlockIdx()) * tilingData->blockFactor;
    if (blockOffset_ >= totalNum_ || tilingData->blockFactor <= 0 || ubLength_ <= 0) {
        blockLength_ = 0;
        return;
    }

    const int64_t remaining = totalNum_ - blockOffset_;
    blockLength_ = remaining < tilingData->blockFactor ? remaining : tilingData->blockFactor;

    inputGMX.SetGlobalBuffer((__gm__ T*)x, totalNum_);
    inputGMY.SetGlobalBuffer((__gm__ T*)y, totalNum_);
    outputGMZ.SetGlobalBuffer((__gm__ T*)z, totalNum_);

    // 两个输入队列和一个输出队列均为双缓冲，共占用 6 个 UB tile。
    pipe.InitBuffer(inputQueueX, BUFFER_NUM, ubLength_ * sizeof(T));
    pipe.InitBuffer(inputQueueY, BUFFER_NUM, ubLength_ * sizeof(T));
    pipe.InitBuffer(outputQueueZ, BUFFER_NUM, ubLength_ * sizeof(T));
}

template <typename T>
__aicore__ inline void Logaddexp<T>::CopyIn(int64_t progress, int64_t currentNum)
{
    LocalTensor<T> xLocal = inputQueueX.AllocTensor<T>();
    LocalTensor<T> yLocal = inputQueueY.AllocTensor<T>();

    const int64_t gmOffset = blockOffset_ + progress;
    if (currentNum % (32 / sizeof(T)) == 0) {
        DataCopy(xLocal, inputGMX[gmOffset], static_cast<uint32_t>(currentNum));
        DataCopy(yLocal, inputGMY[gmOffset], static_cast<uint32_t>(currentNum));
    } else {
        DataCopyExtParams copyParams{1, static_cast<uint32_t>(currentNum * sizeof(T)), 0, 0, 0};
        DataCopyPadExtParams<T> padParams{true, 0, 0, 0};
        DataCopyPad(xLocal, inputGMX[gmOffset], copyParams, padParams);
        DataCopyPad(yLocal, inputGMY[gmOffset], copyParams, padParams);
    }

    inputQueueX.EnQue(xLocal);
    inputQueueY.EnQue(yLocal);
}

template <typename T>
__aicore__ inline void Logaddexp<T>::Compute(int64_t currentNum)
{
    LocalTensor<T> xLocal = inputQueueX.DeQue<T>();
    LocalTensor<T> yLocal = inputQueueY.DeQue<T>();
    LocalTensor<T> zLocal = outputQueueZ.AllocTensor<T>();
    const uint32_t count = static_cast<uint32_t>(currentNum);

    // 稳定形式：max(x, y) + log(1 + exp(min(x, y) - max(x, y)))。
    // 指数输入始终不大于 0，大正数输入不会触发 exp 上溢。
    Max(zLocal, xLocal, yLocal, count);
    Min(xLocal, xLocal, yLocal, count);
    Sub(yLocal, xLocal, zLocal, count);
    Exp(xLocal, yLocal, count);
    Adds(xLocal, xLocal, static_cast<T>(1.0f), count);
    // Log 高阶 API 不允许输入输出地址重叠，因此复用 yLocal 保存结果。
    Log(yLocal, xLocal, count);
    Add(zLocal, zLocal, yLocal, count);

    outputQueueZ.EnQue(zLocal);
    inputQueueX.FreeTensor(xLocal);
    inputQueueY.FreeTensor(yLocal);
}

template <typename T>
__aicore__ inline void Logaddexp<T>::CopyOut(int64_t progress, int64_t currentNum)
{
    LocalTensor<T> zLocal = outputQueueZ.DeQue<T>();
    if (currentNum % (32 / sizeof(T)) == 0) {
        DataCopy(outputGMZ[blockOffset_ + progress], zLocal, static_cast<uint32_t>(currentNum));
    } else {
        DataCopyExtParams copyParams{1, static_cast<uint32_t>(currentNum * sizeof(T)), 0, 0, 0};
        DataCopyPad(outputGMZ[blockOffset_ + progress], zLocal, copyParams);
    }
    outputQueueZ.FreeTensor(zLocal);
}

template <typename T>
__aicore__ inline void Logaddexp<T>::Process()
{
    if (blockLength_ <= 0) {
        return;
    }

    for (int64_t progress = 0; progress < blockLength_; progress += ubLength_) {
        const int64_t remaining = blockLength_ - progress;
        const int64_t currentNum = remaining < ubLength_ ? remaining : ubLength_;
        CopyIn(progress, currentNum);
        Compute(currentNum);
        CopyOut(progress, currentNum);
    }
}

} // namespace NsLogaddexp
#endif // LOGADDEXP_H
