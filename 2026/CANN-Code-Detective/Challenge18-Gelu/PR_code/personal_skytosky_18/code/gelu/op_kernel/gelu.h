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

// tanh 近似公式常量：y = 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
constexpr float GELU_K = 0.79788456f;
constexpr float GELU_B = 0.044715f;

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
    TBuf<TPosition::VECCALC> tempBuf;

    GlobalTensor<T> inputGMX;
    GlobalTensor<T> outputGMY;

    int64_t blockLength_ = 0;
    int64_t ubLength_ = 0;
};

template <typename T>
__aicore__ inline void Gelu<T>::Init(GM_ADDR x, GM_ADDR y, const GeluTilingData* tilingData)
{
    const int64_t totalNum = tilingData->totalNum;
    const int64_t blockOffset = static_cast<int64_t>(GetBlockIdx()) * tilingData->blockFactor;

    blockLength_ = tilingData->blockFactor;
    if (blockOffset >= totalNum) {
        blockLength_ = 0;
    } else if (blockOffset + blockLength_ > totalNum) {
        blockLength_ = totalNum - blockOffset;
    }
    ubLength_ = tilingData->ubFactor;
    if (ubLength_ > blockLength_) {
        ubLength_ = blockLength_;
    }
    if (blockLength_ <= 0 || ubLength_ <= 0) {
        blockLength_ = 0;
        ubLength_ = 0;
        return;
    }

    inputGMX.SetGlobalBuffer((__gm__ T*)x + blockOffset, blockLength_);
    outputGMY.SetGlobalBuffer((__gm__ T*)y + blockOffset, blockLength_);

    const uint32_t bufferBytes = static_cast<uint32_t>(tilingData->ubFactor * sizeof(T));
    pipe.InitBuffer(inputQueueX, BUFFER_NUM, bufferBytes);
    pipe.InitBuffer(outputQueueY, BUFFER_NUM, bufferBytes);
    pipe.InitBuffer(tempBuf, bufferBytes);
}

template <typename T>
__aicore__ inline void Gelu<T>::CopyIn(int64_t progress, int64_t currentNum)
{
    LocalTensor<T> xLocal = inputQueueX.AllocTensor<T>();
    constexpr int64_t alignNum = 32 / sizeof(T);
    if (currentNum % alignNum == 0) {
        DataCopy(xLocal, inputGMX[progress], static_cast<uint32_t>(currentNum));
    } else {
        const DataCopyExtParams copyParams{
            1, static_cast<uint32_t>(currentNum * sizeof(T)), 0, 0, 0};
        const uint8_t padElems = static_cast<uint8_t>(alignNum - currentNum % alignNum);
        const DataCopyPadExtParams<T> padParams{
            true, 0, padElems, static_cast<T>(0)};
        DataCopyPad(xLocal, inputGMX[progress], copyParams, padParams);
    }
    inputQueueX.EnQue(xLocal);
}

template <typename T>
__aicore__ inline void Gelu<T>::Compute(int64_t currentNum)
{
    LocalTensor<T> xLocal = inputQueueX.DeQue<T>();
    LocalTensor<T> yLocal = outputQueueY.AllocTensor<T>();
    LocalTensor<T> tmp = tempBuf.Get<T>();
    const uint32_t count = static_cast<uint32_t>(currentNum);

    // tmp = 0.044715 * x^3 + x
    Mul(tmp, xLocal, xLocal, count);
    Mul(tmp, tmp, xLocal, count);
    Muls(tmp, tmp, static_cast<T>(GELU_B), count);
    Add(tmp, tmp, xLocal, count);
    // tmp = z = sqrt(2/pi) * (x + 0.044715 * x^3)
    Muls(tmp, tmp, static_cast<T>(GELU_K), count);
    // tanh(z) = 2 / (1 + exp(-2z)) - 1，复用 yLocal 存放结果
    Muls(tmp, tmp, static_cast<T>(-2.0), count);
    Exp(tmp, tmp, count);
    Adds(tmp, tmp, static_cast<T>(1.0), count);
    Duplicate(yLocal, static_cast<T>(2.0), count);
    Div(yLocal, yLocal, tmp, count);
    Adds(yLocal, yLocal, static_cast<T>(-1.0), count);
    // y = 0.5 * x * (1 + tanh(z))
    Adds(yLocal, yLocal, static_cast<T>(1.0), count);
    Muls(yLocal, yLocal, static_cast<T>(0.5), count);
    Mul(yLocal, xLocal, yLocal, count);

    outputQueueY.EnQue(yLocal);
    inputQueueX.FreeTensor(xLocal);
}

template <typename T>
__aicore__ inline void Gelu<T>::CopyOut(int64_t progress, int64_t currentNum)
{
    LocalTensor<T> yLocal = outputQueueY.DeQue<T>();
    constexpr int64_t alignNum = 32 / sizeof(T);
    if (currentNum % alignNum == 0) {
        DataCopy(outputGMY[progress], yLocal, static_cast<uint32_t>(currentNum));
    } else {
        const DataCopyExtParams copyParams{
            1, static_cast<uint32_t>(currentNum * sizeof(T)), 0, 0, 0};
        DataCopyPad(outputGMY[progress], yLocal, copyParams);
    }
    outputQueueY.FreeTensor(yLocal);
}

template <typename T>
__aicore__ inline void Gelu<T>::Process()
{
    if (blockLength_ <= 0 || ubLength_ <= 0) {
        return;
    }
    for (int64_t i = 0; i < blockLength_; i += ubLength_) {
        int64_t currentNum = blockLength_ - i;
        if (currentNum > ubLength_) {
            currentNum = ubLength_;
        }
        CopyIn(i, currentNum);
        Compute(currentNum);
        CopyOut(i, currentNum);
    }
}

} // namespace NsGelu
#endif // GELU_H
