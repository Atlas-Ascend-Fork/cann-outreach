/*!
 * \file logaddexp.h
 * \brief Logaddexp 算子 kernel 类定义
 *
 * logaddexp(x, y) = log(exp(x) + exp(y))
 * 数值稳定形式：m = max(x, y); z = m + ln(1 + exp(-|x - y|))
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

    int64_t blockLength_ = 0;  // 本核负责的元素数
    int64_t ubLength_ = 0;     // 单次 UB 循环处理的元素数
};

template <typename T>
__aicore__ inline void Logaddexp<T>::Init(GM_ADDR x, GM_ADDR y, GM_ADDR z, const LogaddexpTilingData* tilingData)
{
    ubLength_ = tilingData->ubFactor > 0 ? tilingData->ubFactor : 1;
    int64_t blockFactor = tilingData->blockFactor > 0 ? tilingData->blockFactor : 1;
    int64_t startOffset = static_cast<int64_t>(AscendC::GetBlockIdx()) * blockFactor;
    int64_t remain = tilingData->totalNum - startOffset;
    blockLength_ = remain > blockFactor ? blockFactor : (remain > 0 ? remain : 0);
    if (blockLength_ <= 0) {
        return;
    }

    inputGMX.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x) + startOffset, blockLength_);
    inputGMY.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(y) + startOffset, blockLength_);
    outputGMZ.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(z) + startOffset, blockLength_);

    pipe.InitBuffer(inputQueueX, BUFFER_NUM, ubLength_ * sizeof(T));
    pipe.InitBuffer(inputQueueY, BUFFER_NUM, ubLength_ * sizeof(T));
    pipe.InitBuffer(outputQueueZ, BUFFER_NUM, ubLength_ * sizeof(T));
}

template <typename T>
__aicore__ inline void Logaddexp<T>::CopyIn(int64_t progress, int64_t currentNum)
{
    LocalTensor<T> xLocal = inputQueueX.AllocTensor<T>();
    LocalTensor<T> yLocal = inputQueueY.AllocTensor<T>();
    int64_t offset = progress * ubLength_;
    if (currentNum == ubLength_) {
        DataCopy(xLocal, inputGMX[offset], static_cast<uint32_t>(currentNum));
        DataCopy(yLocal, inputGMY[offset], static_cast<uint32_t>(currentNum));
    } else {
        DataCopyExtParams copyParams{1, static_cast<uint32_t>(currentNum * sizeof(T)), 0, 0, 0};
        DataCopyPadExtParams<T> padParams{false, 0, 0, static_cast<T>(0)};
        DataCopyPad(xLocal, inputGMX[offset], copyParams, padParams);
        DataCopyPad(yLocal, inputGMY[offset], copyParams, padParams);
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
    int32_t calCount = static_cast<int32_t>(currentNum);

    // z = m = max(x, y)，先借输出 buffer 暂存 m
    Max(zLocal, xLocal, yLocal, calCount);
    // x = min(x, y) - m = -|x - y| <= 0，输入 x 用完即原地复用
    Min(xLocal, xLocal, yLocal, calCount);
    Sub(xLocal, xLocal, zLocal, calCount);
    // x = exp(-|x - y|) = ln 内部量
    Exp(xLocal, xLocal, calCount);
    Adds(xLocal, xLocal, static_cast<T>(1), calCount);
    Ln(xLocal, xLocal, calCount);
    // z = m + ln(1 + exp(-|x - y|))
    Add(zLocal, zLocal, xLocal, calCount);

    outputQueueZ.EnQue<T>(zLocal);
    inputQueueX.FreeTensor(xLocal);
    inputQueueY.FreeTensor(yLocal);
}

template <typename T>
__aicore__ inline void Logaddexp<T>::CopyOut(int64_t progress, int64_t currentNum)
{
    LocalTensor<T> zLocal = outputQueueZ.DeQue<T>();
    int64_t offset = progress * ubLength_;
    if (currentNum == ubLength_) {
        DataCopy(outputGMZ[offset], zLocal, static_cast<uint32_t>(currentNum));
    } else {
        DataCopyExtParams copyParams{1, static_cast<uint32_t>(currentNum * sizeof(T)), 0, 0, 0};
        DataCopyPad(outputGMZ[offset], zLocal, copyParams);
    }
    outputQueueZ.FreeTensor(zLocal);
}

template <typename T>
__aicore__ inline void Logaddexp<T>::Process()
{
    if (blockLength_ <= 0) {
        return;
    }
    int64_t tileNum = (blockLength_ + ubLength_ - 1) / ubLength_;
    for (int64_t i = 0; i < tileNum; ++i) {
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