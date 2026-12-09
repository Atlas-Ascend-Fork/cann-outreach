/*!
 * \file tanh.h
 * \brief Tanh 算子 kernel 类定义
 */

#ifndef TANH_H
#define TANH_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "tanh_tiling_data.h"
#include "tanh_tiling_key.h"

namespace NsTanh {

using namespace AscendC;

constexpr int32_t BUFFER_NUM = 2;
constexpr int64_t MAX_UB_ELEMS = 4096;  // 单次迭代元素数上限，保证多套缓冲合计不超 UB

template <typename T>
class Tanh {
public:
    __aicore__ inline Tanh(){};

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, const TanhTilingData* tilingData);
    __aicore__ inline void Process();

private:
    __aicore__ inline void CopyIn(int64_t progress, int64_t currentNum);
    __aicore__ inline void CopyOut(int64_t progress, int64_t currentNum);
    __aicore__ inline void Compute(int64_t currentNum);

private:
    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueueX;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outputQueueY;
    TBuf<TPosition::VECCALC> calcBuf;

    GlobalTensor<T> inputGMX;
    GlobalTensor<T> outputGMY;

    int64_t totalNum_ = 0;
    int64_t blockLength_ = 0;
    int64_t ubLength_ = 0;
};

template <typename T>
__aicore__ inline void Tanh<T>::Init(GM_ADDR x, GM_ADDR y, const TanhTilingData* tilingData)
{
    inputGMX.SetGlobalBuffer((__gm__ T *)x);
    outputGMY.SetGlobalBuffer((__gm__ T *)y);

    totalNum_ = tilingData->totalNum;
    blockLength_ = tilingData->blockFactor;
    // ubFactor 可能被 tiling 设得很大（如整卡单核场景），此处收敛到安全上限
    ubLength_ = (tilingData->ubFactor < MAX_UB_ELEMS) ? tilingData->ubFactor : MAX_UB_ELEMS;
    if (ubLength_ > 32) {
        ubLength_ = ubLength_ / 32 * 32;  // 32 元素对齐，保证 DataCopy 32B 对齐
    }

    uint32_t unitBytes = (uint32_t)((ubLength_ * sizeof(T) + 31) / 32 * 32);
    pipe.InitBuffer(inputQueueX, BUFFER_NUM, unitBytes);
    pipe.InitBuffer(outputQueueY, BUFFER_NUM, unitBytes);
    pipe.InitBuffer(calcBuf, unitBytes * 2);
}

template <typename T>
__aicore__ inline void Tanh<T>::CopyIn(int64_t progress, int64_t currentNum)
{
    LocalTensor<T> xLocal = inputQueueX.AllocTensor<T>();
    // blockFactor/ubFactor 均 32 元素对齐，保证 GM 地址与拷贝长度 32B 对齐
    int64_t gmOffset = (int64_t)GetBlockIdx() * blockLength_ + progress * ubLength_;
    DataCopy(xLocal, inputGMX[gmOffset], (uint32_t)currentNum);
    inputQueueX.EnQue(xLocal);
}

template <typename T>
__aicore__ inline void Tanh<T>::Compute(int64_t currentNum)
{
    LocalTensor<T> xLocal = inputQueueX.DeQue<T>();
    LocalTensor<T> yLocal = outputQueueY.AllocTensor<T>();
    LocalTensor<T> tLocal = calcBuf.Get<T>();
    LocalTensor<T> eLocal = calcBuf.Get<T>()[ubLength_];

    // y = tanh(x) = 2 / (1 + exp(-2x)) - 1
    Muls(tLocal, xLocal, (T)(-2.0f), currentNum);      // t = -2x
    Exp(eLocal, tLocal, currentNum);                   // e = exp(-2x)
    Adds(eLocal, eLocal, (T)1.0f, currentNum);         // e = 1 + exp(-2x)
    Duplicate(tLocal, (T)2.0f, currentNum);            // 常量 2
    Div(yLocal, tLocal, eLocal, currentNum);           // y = 2 / e
    Adds(yLocal, yLocal, (T)(-1.0f), currentNum);      // y = y - 1

    inputQueueX.FreeTensor(xLocal);
    outputQueueY.EnQue(yLocal);
}

template <typename T>
__aicore__ inline void Tanh<T>::CopyOut(int64_t progress, int64_t currentNum)
{
    LocalTensor<T> yLocal = outputQueueY.DeQue<T>();
    int64_t gmOffset = (int64_t)GetBlockIdx() * blockLength_ + progress * ubLength_;
    DataCopy(outputGMY[gmOffset], yLocal, (uint32_t)currentNum);
    outputQueueY.FreeTensor(yLocal);
}

template <typename T>
__aicore__ inline void Tanh<T>::Process()
{
    int64_t startOffset = (int64_t)GetBlockIdx() * blockLength_;
    if (startOffset >= totalNum_) {
        return;
    }
    int64_t remain = totalNum_ - startOffset;
    int64_t myCount = (remain < blockLength_) ? remain : blockLength_;

    int32_t loopCount = (int32_t)((myCount + ubLength_ - 1) / ubLength_);
    for (int32_t i = 0; i < loopCount; i++) {
        int64_t currentNum = myCount - (int64_t)i * ubLength_;
        if (currentNum > ubLength_) {
            currentNum = ubLength_;
        }
        CopyIn(i, currentNum);
        Compute(currentNum);
        CopyOut(i, currentNum);
    }
}

} // namespace NsTanh
#endif // TANH_H