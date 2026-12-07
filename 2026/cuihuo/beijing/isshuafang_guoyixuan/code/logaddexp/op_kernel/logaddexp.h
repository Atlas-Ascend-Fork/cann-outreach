/*!
 * \file logaddexp.h
 * \brief Logaddexp 算子 kernel 类定义
 *
 * 数值稳定形式（避免 exp 上溢）：
 *   m = max(x, y)
 *   d = min(x, y) - m = -|x - y| <= 0
 *   z = m + log(1 + exp(d))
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
constexpr int64_t UB_ALIGN_BYTES = 32;

template <typename T>
class Logaddexp {
public:
    __aicore__ inline Logaddexp(){};

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, GM_ADDR z, const LogaddexpTilingData* tilingData);
    __aicore__ inline void Process();

private:
    __aicore__ inline void CopyIn(int64_t progress, int64_t currentNum);
    __aicore__ inline void Compute(int64_t currentNum);
    __aicore__ inline void CopyOut(int64_t progress, int64_t currentNum);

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
__aicore__ inline void Logaddexp<T>::Init(GM_ADDR x, GM_ADDR y, GM_ADDR z,
                                          const LogaddexpTilingData* tilingData)
{
    int64_t blockIdx = static_cast<int64_t>(GetBlockIdx());
    int64_t start = blockIdx * tilingData->blockFactor;
    int64_t remain = tilingData->totalNum - start;
    if (remain <= 0) {
        return;
    }
    blockLength_ = remain < tilingData->blockFactor ? remain : tilingData->blockFactor;

    ubLength_ = tilingData->ubFactor;
    if (ubLength_ <= 0) {
        ubLength_ = blockLength_;
    }
    if (ubLength_ > blockLength_) {
        ubLength_ = blockLength_;
    }

    __gm__ T* xPtr = reinterpret_cast<__gm__ T*>(x) + start;
    __gm__ T* yPtr = reinterpret_cast<__gm__ T*>(y) + start;
    __gm__ T* zPtr = reinterpret_cast<__gm__ T*>(z) + start;
    inputGMX.SetGlobalBuffer(xPtr, blockLength_);
    inputGMY.SetGlobalBuffer(yPtr, blockLength_);
    outputGMZ.SetGlobalBuffer(zPtr, blockLength_);

    int64_t tileBytes = ubLength_ * static_cast<int64_t>(sizeof(T));
    uint32_t alignedBytes = static_cast<uint32_t>((tileBytes + UB_ALIGN_BYTES - 1) / UB_ALIGN_BYTES * UB_ALIGN_BYTES);
    pipe.InitBuffer(inputQueueX, BUFFER_NUM, alignedBytes);
    pipe.InitBuffer(inputQueueY, BUFFER_NUM, alignedBytes);
    pipe.InitBuffer(outputQueueZ, BUFFER_NUM, alignedBytes);
}

template <typename T>
__aicore__ inline void Logaddexp<T>::CopyIn(int64_t progress, int64_t currentNum)
{
    LocalTensor<T> localX = inputQueueX.AllocTensor<T>();
    LocalTensor<T> localY = inputQueueY.AllocTensor<T>();

    // DataCopyPad 支持非 32B 对齐的尾块长度，避免越界读写
    DataCopyExtParams copyParams{1, static_cast<uint32_t>(currentNum * static_cast<int64_t>(sizeof(T))), 0, 0, 0};
    DataCopyPadExtParams<T> padParams{false, 0, 0, 0};
    DataCopyPad(localX, inputGMX[progress], copyParams, padParams);
    DataCopyPad(localY, inputGMY[progress], copyParams, padParams);

    inputQueueX.EnQue(localX);
    inputQueueY.EnQue(localY);
}

template <typename T>
__aicore__ inline void Logaddexp<T>::Compute(int64_t currentNum)
{
    LocalTensor<T> x = inputQueueX.DeQue<T>();
    LocalTensor<T> y = inputQueueY.DeQue<T>();
    LocalTensor<T> z = outputQueueZ.AllocTensor<T>();

    // z = max(x, y)
    Max(z, x, y, currentNum);
    // x = min(x, y) - max(x, y) = -|x - y| <= 0
    Min(x, x, y, currentNum);
    Sub(x, x, z, currentNum);
    // x = log(1 + exp(x)), exp 不会上溢
    Exp(x, x, currentNum);
    Adds(x, x, static_cast<T>(1), currentNum);
    Ln(x, x, currentNum);
    // z = m + log(1 + exp(d))
    Add(z, z, x, currentNum);

    inputQueueX.FreeTensor(x);
    inputQueueY.FreeTensor(y);
    outputQueueZ.EnQue(z);
}

template <typename T>
__aicore__ inline void Logaddexp<T>::CopyOut(int64_t progress, int64_t currentNum)
{
    LocalTensor<T> z = outputQueueZ.DeQue<T>();
    DataCopyExtParams copyParams{1, static_cast<uint32_t>(currentNum * static_cast<int64_t>(sizeof(T))), 0, 0, 0};
    DataCopyPad(outputGMZ[progress], z, copyParams);
    outputQueueZ.FreeTensor(z);
}

template <typename T>
__aicore__ inline void Logaddexp<T>::Process()
{
    if (blockLength_ <= 0) {
        return;
    }
    int64_t tileNum = (blockLength_ + ubLength_ - 1) / ubLength_;
    // 预取下一块，使下一个 tile 的 MTE2 与当前 tile 的向量计算重叠
    CopyIn(0, tileNum > 1 ? ubLength_ : blockLength_);
    for (int64_t i = 0; i < tileNum; ++i) {
        int64_t offset = i * ubLength_;
        int64_t currentNum = blockLength_ - offset;
        if (currentNum > ubLength_) {
            currentNum = ubLength_;
        }
        if (i + 1 < tileNum) {
            int64_t nextOffset = offset + ubLength_;
            int64_t nextNum = blockLength_ - nextOffset;
            if (nextNum > ubLength_) {
                nextNum = ubLength_;
            }
            CopyIn(nextOffset, nextNum);
        }
        Compute(currentNum);
        CopyOut(offset, currentNum);
    }
}

} // namespace NsLogaddexp
#endif // LOGADDEXP_H
