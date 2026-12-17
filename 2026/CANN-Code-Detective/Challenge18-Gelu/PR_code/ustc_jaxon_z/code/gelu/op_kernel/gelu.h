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
constexpr float GELU_K = 0.7978845608f;  // sqrt(2 / pi)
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
    TBuf<TPosition::VECCALC> tmpBuffer;

    GlobalTensor<T> inputGMX;
    GlobalTensor<T> outputGMY;

    int64_t blockLength_ = 0;
    int64_t ubLength_ = 0;
    int64_t stepLength_ = 0;
    int64_t stepNum_ = 0;
};

template <typename T>
__aicore__ inline void Gelu<T>::Init(GM_ADDR x, GM_ADDR y, const GeluTilingData* tilingData)
{
    const int64_t totalNum = tilingData->totalNum;
    const int64_t blockFactor = tilingData->blockFactor;
    const int64_t ubFactor = tilingData->ubFactor;

    const int64_t blockOffset = static_cast<int64_t>(GetBlockIdx()) * blockFactor;
    if (blockOffset >= totalNum) {
        return;
    }
    const int64_t remain = totalNum - blockOffset;
    blockLength_ = blockFactor < remain ? blockFactor : remain;
    ubLength_ = ubFactor < blockLength_ ? ubFactor : blockLength_;

    // 每个 step 只取 ubLength_ 的一部分，保证 输入/输出双缓冲 + 1 个临时 Tensor 均能放入 UB
    constexpr int64_t ALIGN_NUM = 32 / static_cast<int64_t>(sizeof(T));
    stepLength_ = (ubLength_ / BUFFER_NUM) / ALIGN_NUM * ALIGN_NUM;
    if (stepLength_ <= 0) {
        // 向上取整到 32B 对齐，避免小 shape 下 bufferBytes 非对齐与 DataCopyPad 补齐越界
        stepLength_ = (ubLength_ + ALIGN_NUM - 1) / ALIGN_NUM * ALIGN_NUM;
    }
    stepNum_ = (blockLength_ + stepLength_ - 1) / stepLength_;

    inputGMX.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x) + blockOffset, blockLength_);
    outputGMY.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(y) + blockOffset, blockLength_);

    const int64_t bufferBytes = stepLength_ * static_cast<int64_t>(sizeof(T));
    pipe.InitBuffer(inputQueueX, BUFFER_NUM, bufferBytes);
    pipe.InitBuffer(outputQueueY, BUFFER_NUM, bufferBytes);
    pipe.InitBuffer(tmpBuffer, bufferBytes);
}

template <typename T>
__aicore__ inline void Gelu<T>::CopyIn(int64_t progress, int64_t currentNum)
{
    LocalTensor<T> xLocal = inputQueueX.AllocTensor<T>();
    constexpr int64_t ALIGN_NUM = 32 / static_cast<int64_t>(sizeof(T));
    const int64_t offset = progress * stepLength_;
    if (currentNum % ALIGN_NUM == 0) {
        DataCopy(xLocal, inputGMX[offset], currentNum);
    } else {
        DataCopyExtParams copyParams{1, static_cast<uint32_t>(currentNum * sizeof(T)), 0, 0, 0};
        DataCopyPadExtParams<T> padParams{true, 0, static_cast<uint8_t>(ALIGN_NUM - currentNum % ALIGN_NUM), static_cast<T>(0)};
        DataCopyPad(xLocal, inputGMX[offset], copyParams, padParams);
    }
    inputQueueX.EnQue(xLocal);
}

template <typename T>
__aicore__ inline void Gelu<T>::Compute(int64_t currentNum)
{
    LocalTensor<T> xLocal = inputQueueX.DeQue<T>();
    LocalTensor<T> yLocal = outputQueueY.AllocTensor<T>();
    LocalTensor<T> tmpLocal = tmpBuffer.Get<T>();

    const uint32_t count = static_cast<uint32_t>(currentNum);

    // tmp = x^3
    Mul(tmpLocal, xLocal, xLocal, count);
    Mul(tmpLocal, tmpLocal, xLocal, count);
    // tmp = x + 0.044715 * x^3
    Duplicate(yLocal, static_cast<T>(GELU_B), count);
    Mul(tmpLocal, tmpLocal, yLocal, count);
    Add(tmpLocal, tmpLocal, xLocal, count);
    // tmp = sqrt(2/pi) * (x + 0.044715 * x^3)
    Duplicate(yLocal, static_cast<T>(GELU_K), count);
    Mul(tmpLocal, tmpLocal, yLocal, count);
    // y = tanh(tmp)（Tanh 要求 dst 与 src 地址不重叠）
    Tanh(yLocal, tmpLocal, count);
    // y = 0.5 * (1 + tanh(tmp))
    Duplicate(tmpLocal, static_cast<T>(1.0f), count);
    Add(yLocal, yLocal, tmpLocal, count);
    Duplicate(tmpLocal, static_cast<T>(0.5f), count);
    Mul(yLocal, yLocal, tmpLocal, count);
    // y = x * 0.5 * (1 + tanh(tmp))
    Mul(yLocal, xLocal, yLocal, count);

    outputQueueY.EnQue(yLocal);
    inputQueueX.FreeTensor(xLocal);
}

template <typename T>
__aicore__ inline void Gelu<T>::CopyOut(int64_t progress, int64_t currentNum)
{
    LocalTensor<T> yLocal = outputQueueY.DeQue<T>();
    constexpr int64_t ALIGN_NUM = 32 / static_cast<int64_t>(sizeof(T));
    const int64_t offset = progress * stepLength_;
    if (currentNum % ALIGN_NUM == 0) {
        DataCopy(outputGMY[offset], yLocal, currentNum);
    } else {
        DataCopyExtParams copyParams{1, static_cast<uint32_t>(currentNum * sizeof(T)), 0, 0, 0};
        DataCopyPad(outputGMY[offset], yLocal, copyParams);
    }
    outputQueueY.FreeTensor(yLocal);
}

template <typename T>
__aicore__ inline void Gelu<T>::Process()
{
    for (int64_t i = 0; i < stepNum_; ++i) {
        int64_t currentNum = blockLength_ - i * stepLength_;
        if (currentNum > stepLength_) {
            currentNum = stepLength_;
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
