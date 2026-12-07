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

// UB 上 x/y/z 三块 buffer 的双缓冲流水深度，需与 op_host tiling 中的取值一致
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

    GlobalTensor<T> inputGMX;
    GlobalTensor<T> inputGMY;
    GlobalTensor<T> outputGMZ;

    int64_t totalNum_ = 0;
    int64_t blockLength_ = 0;
    int64_t ubLength_ = 0;
};

template <typename T>
__aicore__ inline void Logaddexp<T>::Init(GM_ADDR x, GM_ADDR y, GM_ADDR z, const LogaddexpTilingData* tilingData)
{
    totalNum_ = tilingData->totalNum;
    blockLength_ = tilingData->blockFactor;
    ubLength_ = tilingData->ubFactor;

    inputGMX.SetGlobalBuffer((__gm__ T*)x, totalNum_);
    inputGMY.SetGlobalBuffer((__gm__ T*)y, totalNum_);
    outputGMZ.SetGlobalBuffer((__gm__ T*)z, totalNum_);

    pipe.InitBuffer(inputQueueX, BUFFER_NUM, ubLength_ * sizeof(T));
    pipe.InitBuffer(inputQueueY, BUFFER_NUM, ubLength_ * sizeof(T));
    pipe.InitBuffer(outputQueueZ, BUFFER_NUM, ubLength_ * sizeof(T));
}

template <typename T>
__aicore__ inline void Logaddexp<T>::CopyIn(int64_t offset, int64_t currentNum)
{
    LocalTensor<T> xLocal = inputQueueX.AllocTensor<T>();
    LocalTensor<T> yLocal = inputQueueY.AllocTensor<T>();

    // 按真实元素字节数搬运，尾块不做 32B 越界读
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
    LocalTensor<T> xLocal = inputQueueX.DeQue<T>();
    LocalTensor<T> yLocal = inputQueueY.DeQue<T>();
    LocalTensor<T> zLocal = outputQueueZ.AllocTensor<T>();

    const int32_t count = static_cast<int32_t>(currentNum);
    // 数值稳定形式：z = max(x, y) + log1p(exp(-|x - y|))
    // 直接 exp(x) / exp(y) 在 x 或 y 较大时会溢出
    Max(zLocal, xLocal, yLocal, count);       // z = max(x, y)
    Sub(xLocal, xLocal, yLocal, count);       // x = x - y
    Abs(xLocal, xLocal, count);               // x = |x - y|
    Muls(xLocal, xLocal, static_cast<T>(-1), count); // x = -|x - y|
    Exp(xLocal, xLocal, count);               // x = exp(-|x - y|)
    Adds(xLocal, xLocal, static_cast<T>(1), count);  // x = 1 + exp(-|x - y|)
    Ln(xLocal, xLocal, count);                // x = log(1 + exp(-|x - y|)) = log1p(exp(-|x - y|))
    Add(zLocal, zLocal, xLocal, count);       // z = max(x, y) + log1p(...)

    outputQueueZ.EnQue<T>(zLocal);
    inputQueueX.FreeTensor(xLocal);
    inputQueueY.FreeTensor(yLocal);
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
    if (totalNum_ <= 0) {
        return;
    }

    const int64_t blockIdx = static_cast<int64_t>(GetBlockIdx());
    const int64_t start = blockIdx * blockLength_;
    if (start >= totalNum_) {
        return;
    }

    int64_t curBlock = totalNum_ - start;
    if (curBlock > blockLength_) {
        curBlock = blockLength_;
    }
    const int64_t loopCount = (curBlock + ubLength_ - 1) / ubLength_;

    // 先预取第一块，后续每次在计算当前块前预取下一块，
    // 让 MTE2 搬运、向量计算、MTE3 回写形成多级流水
    CopyIn(start, curBlock < ubLength_ ? curBlock : ubLength_);
    for (int64_t i = 0; i < loopCount; ++i) {
        if (i + 1 < loopCount) {
            const int64_t nextOffset = start + (i + 1) * ubLength_;
            const int64_t nextRemain = curBlock - (i + 1) * ubLength_;
            CopyIn(nextOffset, nextRemain < ubLength_ ? nextRemain : ubLength_);
        }
        const int64_t offset = start + i * ubLength_;
        int64_t currentNum = curBlock - i * ubLength_;
        if (currentNum > ubLength_) {
            currentNum = ubLength_;
        }
        Compute(currentNum);
        CopyOut(offset, currentNum);
    }
}

} // namespace NsLogaddexp
#endif // LOGADDEXP_H
