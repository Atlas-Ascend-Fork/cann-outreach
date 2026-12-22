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
constexpr int64_t VEC_BYTES = 256;
constexpr float GELU_K = 0.7978845608028654f; // sqrt(2/pi)
constexpr float GELU_B = 0.044715f;           // 三次项系数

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
    __aicore__ inline int64_t AlignUp(int64_t v, int64_t a) { return (v + a - 1) / a * a; }

private:
    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueueX;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outputQueueY;
    TBuf<TPosition::VECCALC> tmpBuf_;

    GlobalTensor<T> inputGMX;
    GlobalTensor<T> outputGMY;

    int64_t blockLength_ = 0;
    int64_t ubLength_ = 0;
    int64_t alignElems_ = 1;
};

template <typename T>
__aicore__ inline void Gelu<T>::Init(GM_ADDR x, GM_ADDR y, const GeluTilingData* tilingData)
{
    alignElems_ = VEC_BYTES / static_cast<int64_t>(sizeof(T)); // float:64 half:128

    blockLength_ = 0;
    ubLength_ = (tilingData->ubFactor > 0) ? tilingData->ubFactor : tilingData->blockFactor;
    if (ubLength_ <= 0) {
        ubLength_ = alignElems_;
    }

    const int64_t blockIdx = static_cast<int64_t>(GetBlockIdx());
    const int64_t offset = blockIdx * tilingData->blockFactor;
    if (offset >= tilingData->totalNum) {
        return;
    }
    const int64_t remain = tilingData->totalNum - offset;
    blockLength_ = (remain < tilingData->blockFactor) ? remain : tilingData->blockFactor;
    if (blockLength_ <= 0) {
        return;
    }
    if (ubLength_ > blockLength_) {
        ubLength_ = AlignUp(blockLength_, alignElems_);
    }
    if (ubLength_ < alignElems_) {
        ubLength_ = alignElems_;
    }
    ubLength_ = AlignUp(ubLength_, alignElems_);

    const int64_t gmLength = AlignUp(blockLength_, alignElems_);
    inputGMX.SetGlobalBuffer((__gm__ T*)x + offset, gmLength);
    outputGMY.SetGlobalBuffer((__gm__ T*)y + offset, gmLength);

    const uint32_t bufferBytes = static_cast<uint32_t>(ubLength_ * static_cast<int64_t>(sizeof(T)));
    pipe.InitBuffer(inputQueueX, BUFFER_NUM, bufferBytes);
    pipe.InitBuffer(outputQueueY, BUFFER_NUM, bufferBytes);
    // float 路径需要 1 个临时 float buffer（Sigmoid 输出），half 路径需要 3 个 float 中间 buffer
    const int64_t floatBufNum = (sizeof(T) == 2) ? 3 : 1;
    pipe.InitBuffer(tmpBuf_, static_cast<uint32_t>(ubLength_ * static_cast<int64_t>(sizeof(float)) * floatBufNum));
}

template <typename T>
__aicore__ inline void Gelu<T>::CopyIn(int64_t progress, int64_t currentNum)
{
    LocalTensor<T> xLocal = inputQueueX.AllocTensor<T>();
    const int64_t offset = progress * ubLength_;
    DataCopy(xLocal, inputGMX[offset], static_cast<uint32_t>(AlignUp(currentNum, alignElems_)));
    inputQueueX.EnQue(xLocal);
}

template <typename T>
__aicore__ inline void Gelu<T>::Compute(int64_t currentNum)
{
    const uint32_t count = static_cast<uint32_t>(AlignUp(currentNum, alignElems_));
    LocalTensor<T> xLocal = inputQueueX.DeQue<T>();
    LocalTensor<T> yLocal = outputQueueY.AllocTensor<T>();

    // tanh 近似公式：y = 0.5 * x * (1 + tanh(k * (x + b * x^3)))
    // 恒等变形：0.5 * (1 + tanh(z)) = sigmoid(2z)，避免 2*sigmoid-1 的相消误差
    // 即 y = x * sigmoid(2k * (x + b * x^3))
    if constexpr (sizeof(T) == 2) {
        // half 路径：转 float 计算，再转回 half，保证精度
        LocalTensor<float> bufF = tmpBuf_.Get<float>();
        LocalTensor<float> xF = bufF;
        LocalTensor<float> yF = bufF[ubLength_];
        LocalTensor<float> tF = bufF[ubLength_ * 2];

        Cast(xF, xLocal, RoundMode::CAST_NONE, count);   // half -> float
        Mul(yF, xF, xF, count);                          // x^2
        Mul(yF, yF, xF, count);                          // x^3
        Muls(yF, yF, GELU_B, count);                     // b * x^3
        Add(yF, yF, xF, count);                          // x + b * x^3
        Muls(yF, yF, 2.0f * GELU_K, count);              // 2k * (x + b * x^3)
        Sigmoid(tF, yF, count);                          // sigmoid(2z)
        Mul(yF, tF, xF, count);                          // x * sigmoid(2z)
        Cast(yLocal, yF, RoundMode::CAST_ROUND, count);  // float -> half
    } else {
        LocalTensor<float> tF = tmpBuf_.Get<float>();

        Mul(yLocal, xLocal, xLocal, count);              // x^2
        Mul(yLocal, yLocal, xLocal, count);              // x^3
        Muls(yLocal, yLocal, GELU_B, count);             // b * x^3
        Add(yLocal, yLocal, xLocal, count);              // x + b * x^3
        Muls(yLocal, yLocal, 2.0f * GELU_K, count);      // 2k * (x + b * x^3)
        Sigmoid(tF, yLocal, count);                      // sigmoid(2z)
        Mul(yLocal, tF, xLocal, count);                  // x * sigmoid(2z)
    }

    outputQueueY.EnQue(yLocal);
    inputQueueX.FreeTensor(xLocal);
}

template <typename T>
__aicore__ inline void Gelu<T>::CopyOut(int64_t progress, int64_t currentNum)
{
    LocalTensor<T> yLocal = outputQueueY.DeQue<T>();
    DataCopy(outputGMY[progress * ubLength_], yLocal, static_cast<uint32_t>(currentNum));
    outputQueueY.FreeTensor(yLocal);
}

template <typename T>
__aicore__ inline void Gelu<T>::Process()
{
    if (blockLength_ <= 0) {
        return;
    }
    const int64_t loopCount = (blockLength_ + ubLength_ - 1) / ubLength_;
    for (int64_t progress = 0; progress < loopCount; ++progress) {
        const int64_t remain = blockLength_ - progress * ubLength_;
        const int64_t currentNum = (remain < ubLength_) ? remain : ubLength_;
        CopyIn(progress, currentNum);
        Compute(currentNum);
        CopyOut(progress, currentNum);
    }
}

} // namespace NsGelu
#endif // GELU_H
