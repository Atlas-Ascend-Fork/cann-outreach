/*!
 * \file gelu.h
 * \brief Gelu 算子 kernel 类定义
 */

#ifndef GELU_H
#define GELU_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "gelu_tiling_data.h"
#include "gelu_tiling_key.h"

namespace NsGelu {

using namespace AscendC;

constexpr int32_t BUFFER_NUM = 2;

template <typename T>
class Gelu {
public:
    __aicore__ inline Gelu(){};

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, const GeluTilingData* tilingData);
    __aicore__ inline void Process();

private:
    __aicore__ inline void CopyIn(int64_t progress, int64_t currentNum);
    __aicore__ inline void CopyOut(int64_t progress, int64_t currentNum);
    __aicore__ inline void Compute(int64_t currentNum);

private:
    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueueX;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outputQueueY;

    TBuf<TPosition::VECCALC> tmpBufferA;
    TBuf<TPosition::VECCALC> tmpBufferB;

    GlobalTensor<T> inputGMX;
    GlobalTensor<T> outputGMY;

    int64_t blockLength_ = 0;
    int64_t ubLength_ = 0;
    int64_t tileNum_ = 0;
};

template <typename T>
__aicore__ inline void Gelu<T>::Init(GM_ADDR x, GM_ADDR y, const GeluTilingData* tilingData)
{
    const int64_t totalNum = tilingData->totalNum;
    const int64_t blockOffset = static_cast<int64_t>(GetBlockIdx()) * tilingData->blockFactor;

    blockLength_ = tilingData->blockFactor;
    if (blockOffset + blockLength_ > totalNum) {
        blockLength_ = totalNum - blockOffset;
    }
    if (blockLength_ <= 0) {
        blockLength_ = 0;
        ubLength_ = 0;
        tileNum_ = 0;
        return;
    }

    ubLength_ = tilingData->ubFactor;
    if (ubLength_ > blockLength_) {
        ubLength_ = blockLength_;
    }
    if (ubLength_ <= 0) {
        tileNum_ = 0;
        return;
    }
    tileNum_ = (blockLength_ + ubLength_ - 1) / ubLength_;

    inputGMX.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x) + blockOffset, blockLength_);
    outputGMY.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(y) + blockOffset, blockLength_);

    pipe.InitBuffer(inputQueueX, BUFFER_NUM, static_cast<uint32_t>(ubLength_ * sizeof(T)));
    pipe.InitBuffer(outputQueueY, BUFFER_NUM, static_cast<uint32_t>(ubLength_ * sizeof(T)));
    pipe.InitBuffer(tmpBufferA, static_cast<uint32_t>(ubLength_ * sizeof(T)));
    pipe.InitBuffer(tmpBufferB, static_cast<uint32_t>(ubLength_ * sizeof(T)));
}

template <typename T>
__aicore__ inline void Gelu<T>::CopyIn(int64_t progress, int64_t currentNum)
{
    LocalTensor<T> xLocal = inputQueueX.AllocTensor<T>();
    const int64_t offset = progress * ubLength_;

    constexpr int64_t alignNum = 32 / sizeof(T);
    if (currentNum % alignNum == 0) {
        DataCopy(xLocal, inputGMX[offset], static_cast<uint32_t>(currentNum));
    } else {
        const DataCopyExtParams copyParams{
            1, static_cast<uint32_t>(currentNum * sizeof(T)), 0, 0, 0};
        const uint8_t padElems = static_cast<uint8_t>(alignNum - currentNum % alignNum);
        const DataCopyPadExtParams<T> padParams{true, 0, padElems, static_cast<T>(0)};
        DataCopyPad(xLocal, inputGMX[offset], copyParams, padParams);
    }
    inputQueueX.EnQue(xLocal);
}

template <typename T>
__aicore__ inline void Gelu<T>::Compute(int64_t currentNum)
{
    LocalTensor<T> xLocal = inputQueueX.DeQue<T>();
    LocalTensor<T> yLocal = outputQueueY.AllocTensor<T>();
    LocalTensor<T> tmpA = tmpBufferA.Get<T>();
    LocalTensor<T> tmpB = tmpBufferB.Get<T>();
    const uint32_t count = static_cast<uint32_t>(currentNum);

    const T k0 = static_cast<T>(0.7978845608028654); // sqrt(2/pi)
    const T k1 = static_cast<T>(0.044715);           // 三次项系数
    const T two = static_cast<T>(2.0);
    const T negTwo = static_cast<T>(-2.0);
    const T one = static_cast<T>(1.0);
    const T negOne = static_cast<T>(-1.0);
    const T halfValue = static_cast<T>(0.5);

    // tmpA = x^2
    Mul(tmpA, xLocal, xLocal, count);
    // tmpA = x^3
    Mul(tmpA, tmpA, xLocal, count);
    // tmpA = 0.044715 * x^3
    Muls(tmpA, tmpA, k1, count);
    // tmpA = x + 0.044715 * x^3
    Add(tmpA, tmpA, xLocal, count);
    // tmpA = sqrt(2/pi) * (x + 0.044715 * x^3)
    Muls(tmpA, tmpA, k0, count);

    // tanh(tmpA) = 2 / (1 + exp(-2 * tmpA)) - 1
    Muls(tmpB, tmpA, negTwo, count);
    Exp(tmpB, tmpB, count);
    Adds(tmpB, tmpB, one, count);
    // tmpA 已不再需要，复用为常量 2 的向量，节省一块临时 Tensor
    Duplicate(tmpA, two, count);
    Div(tmpA, tmpA, tmpB, count);
    Adds(tmpA, tmpA, negOne, count);

    // y = 0.5 * x * (1 + tanh(...))
    Adds(tmpA, tmpA, one, count);
    Muls(tmpA, tmpA, halfValue, count);
    Mul(yLocal, xLocal, tmpA, count);

    outputQueueY.EnQue(yLocal);
    inputQueueX.FreeTensor(xLocal);
}

template <typename T>
__aicore__ inline void Gelu<T>::CopyOut(int64_t progress, int64_t currentNum)
{
    LocalTensor<T> yLocal = outputQueueY.DeQue<T>();
    const int64_t offset = progress * ubLength_;

    constexpr int64_t alignNum = 32 / sizeof(T);
    if (currentNum % alignNum == 0) {
        DataCopy(outputGMY[offset], yLocal, static_cast<uint32_t>(currentNum));
    } else {
        const DataCopyExtParams copyParams{
            1, static_cast<uint32_t>(currentNum * sizeof(T)), 0, 0, 0};
        DataCopyPad(outputGMY[offset], yLocal, copyParams);
    }
    outputQueueY.FreeTensor(yLocal);
}

template <typename T>
__aicore__ inline void Gelu<T>::Process()
{
    if (blockLength_ <= 0 || tileNum_ <= 0) {
        return;
    }
    for (int64_t i = 0; i < tileNum_; i++) {
        int64_t currentNum = blockLength_ - i * ubLength_;
        if (currentNum > ubLength_) {
            currentNum = ubLength_;
        }
        if (currentNum <= 0) {
            break;
        }
        CopyIn(i, currentNum);
        Compute(currentNum);
        CopyOut(i, currentNum);
    }
}

} // namespace NsGelu
#endif // GELU_H
