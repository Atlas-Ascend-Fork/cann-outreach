/*!
 * \file logaddexp.h
 * \brief Logaddexp 算子 kernel 类定义
 *
 * 数值稳定实现: z = max(x, y) + log(1 + exp(-|x - y|))
 * 避免直接计算 exp(x) + exp(y) 在大数输入下的 float32 上溢。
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
// 3 个队列（x/y/z）各双缓冲，单块上限 7168 个 float:
// 3 * 2 * 7168 * 4 = 172032 B, 低于 2201 架构 184 KiB 的 UB 可用上限。
constexpr int64_t MAX_TILE = 7168;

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

    GlobalTensor<T> inputGMX;
    GlobalTensor<T> inputGMY;
    GlobalTensor<T> outputGMZ;

    int64_t blockLength_ = 0;
    int64_t ubLength_ = 0;
};

template <typename T>
__aicore__ inline void Logaddexp<T>::Init(GM_ADDR x, GM_ADDR y, GM_ADDR z, const LogaddexpTilingData* tilingData)
{
    int64_t blockIdx = AscendC::GetBlockIdx();
    int64_t blockOffset = blockIdx * tilingData->blockFactor;
    int64_t remainder = tilingData->totalNum - blockOffset;
    blockLength_ = (remainder > tilingData->blockFactor) ? tilingData->blockFactor : remainder;
    if (blockLength_ < 0) {
        blockLength_ = 0;
    }
    if (blockLength_ <= 0) {
        return;
    }

    ubLength_ = tilingData->ubFactor;
    if (ubLength_ <= 0) {
        ubLength_ = blockLength_;
    }
    if (ubLength_ > MAX_TILE) {
        ubLength_ = MAX_TILE;
    }
    if (ubLength_ > blockLength_) {
        ubLength_ = blockLength_;
    }

    inputGMX.SetGlobalBuffer((__gm__ T*)x + blockOffset, blockLength_);
    inputGMY.SetGlobalBuffer((__gm__ T*)y + blockOffset, blockLength_);
    outputGMZ.SetGlobalBuffer((__gm__ T*)z + blockOffset, blockLength_);

    pipe.InitBuffer(inputQueueX, BUFFER_NUM, ubLength_ * sizeof(T));
    pipe.InitBuffer(inputQueueY, BUFFER_NUM, ubLength_ * sizeof(T));
    pipe.InitBuffer(outputQueueZ, BUFFER_NUM, ubLength_ * sizeof(T));
}

template <typename T>
__aicore__ inline void Logaddexp<T>::CopyIn(int64_t offset, int64_t currentNum)
{
    LocalTensor<T> xLocal = inputQueueX.template AllocTensor<T>();
    LocalTensor<T> yLocal = inputQueueY.template AllocTensor<T>();

    DataCopyExtParams copyParams{1, static_cast<uint32_t>(currentNum * sizeof(T)), 0, 0, 0};
    DataCopyPadExtParams<T> padParams{false, 0, 0, static_cast<T>(0)};
    DataCopyPad(xLocal, inputGMX[offset], copyParams, padParams);
    DataCopyPad(yLocal, inputGMY[offset], copyParams, padParams);

    inputQueueX.EnQue(xLocal);
    inputQueueY.EnQue(yLocal);
}

template <typename T>
__aicore__ inline void Logaddexp<T>::Compute(int64_t currentNum)
{
    LocalTensor<T> xLocal = inputQueueX.template DeQue<T>();
    LocalTensor<T> yLocal = inputQueueY.template DeQue<T>();
    LocalTensor<T> zLocal = outputQueueZ.template AllocTensor<T>();

    int32_t count = static_cast<int32_t>(currentNum);
    // z = max(x, y)
    Max(zLocal, xLocal, yLocal, count);
    // x <- |x - y|
    Sub(xLocal, xLocal, yLocal, count);
    Abs(xLocal, xLocal, count);
    // x <- log(1 + exp(-|x - y|))
    Muls(xLocal, xLocal, static_cast<T>(-1), count);
    Exp(xLocal, xLocal, count);
    Adds(xLocal, xLocal, static_cast<T>(1), count);
    Ln(xLocal, xLocal, count);
    // z <- max(x, y) + log(1 + exp(-|x - y|))
    Add(zLocal, zLocal, xLocal, count);

    outputQueueZ.EnQue(zLocal);
    inputQueueX.FreeTensor(xLocal);
    inputQueueY.FreeTensor(yLocal);
}

template <typename T>
__aicore__ inline void Logaddexp<T>::CopyOut(int64_t offset, int64_t currentNum)
{
    LocalTensor<T> zLocal = outputQueueZ.template DeQue<T>();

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
    int64_t loopCount = (blockLength_ + ubLength_ - 1) / ubLength_;
    for (int64_t i = 0; i < loopCount; ++i) {
        int64_t offset = i * ubLength_;
        int64_t remainder = blockLength_ - offset;
        int64_t currentNum = (remainder > ubLength_) ? ubLength_ : remainder;
        CopyIn(offset, currentNum);
        Compute(currentNum);
        CopyOut(offset, currentNum);
    }
}

} // namespace NsLogaddexp
#endif // LOGADDEXP_H
