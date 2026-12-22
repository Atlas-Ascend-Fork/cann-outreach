/*!
 * \file gelu.h
 * \brief Gelu 算子 kernel 类定义
 *
 * 语义：y = 0.5 * x * (1 + tanh(K1 * (x + K2 * x^3)))
 *       K1 = sqrt(2 / pi)，K2 = 0.044715
 *
 * 计算形式（与上式数学等价，且数值稳定）：
 *   令 s = 2 * K1 * (x + K2 * x^3)，则 0.5 * (1 + tanh(s / 2)) = sigmoid(s)，
 *   y = x * sigmoid(s) = x * exp(min(s, 0)) / (1 + exp(-|s|))
 *   负半轴直接乘 exp(s)，不存在 1 + tanh(s/2) 的相消：fp32 下 1 + tanh 的最小非零
 *   值是 5.96e-8（tanh 输入再小就舍成 -1），而参考实现在 x ≈ -5 处的该值是 1e-7 量级、
 *   在 x <= -6 处小到 1e-11 ~ 0，直接算 1 + tanh 会把这些点的相对误差放大到 1e-1 量级。
 *
 * 结构：
 *   - TPipe + TQue（BUFFER_NUM = 2）做输入/输出的双缓冲，三段式 CopyIn/Compute/CopyOut；
 *   - 两块 TBuf<VECCALC> 按 tile 交替复用，承载 fp32 计算中间量；
 *   - fp16 输入先 Cast 到 fp32 计算，最后一次 CAST_RINT 舍回 half。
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
constexpr int64_t UB_ALIGN_BYTES = 32;

// y = x * exp(min(s, 0)) / (1 + exp(-|s|))，s = GELU_K0 * (x + GELU_B * x^3)
constexpr float GELU_K0 = 1.5957691216F;  // 2 * sqrt(2 / pi)
constexpr float GELU_B = 0.044715F;
constexpr float GELU_ZERO = 0.0F;
constexpr float GELU_ONE = 1.0F;
constexpr float GELU_NEG_ONE = -1.0F;

template <typename T>
__aicore__ inline constexpr int64_t ElemPerBlock()
{
    return UB_ALIGN_BYTES / static_cast<int64_t>(sizeof(T));
}

// 每个元素的 fp32 scratch 份数：fp32 输入可直接复用（3 份），fp16 需要多一份 Cast 目标（4 份）
template <typename T>
__aicore__ inline constexpr int64_t ScratchFloatNum()
{
    return (sizeof(T) == sizeof(float)) ? 3 : 4;
}

template <typename T>
class Gelu {
public:
    __aicore__ inline Gelu(){};

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, const GeluTilingData* tilingData);
    __aicore__ inline void Process();

private:
    __aicore__ inline void CopyIn(int64_t progress, int64_t currentNum);
    __aicore__ inline void CopyOut(int64_t progress, int64_t currentNum);
    __aicore__ inline void Compute(int64_t currentNum, bool useSecond);

private:
    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueueX;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outputQueueY;
    TBuf<TPosition::VECCALC> scratchBufA;
    TBuf<TPosition::VECCALC> scratchBufB;

    GlobalTensor<T> inputGMX;
    GlobalTensor<T> outputGMY;

    int64_t blockLength_ = 0;
    int64_t ubLength_ = 0;
};

template <typename T>
__aicore__ inline void Gelu<T>::Init(GM_ADDR x, GM_ADDR y, const GeluTilingData* tilingData)
{
    const int64_t totalNum = tilingData->totalNum;
    const int64_t blockFactor = tilingData->blockFactor;
    const int64_t blockIdx = static_cast<int64_t>(GetBlockIdx());
    const int64_t start = blockIdx * blockFactor;
    int64_t blockLength = blockFactor;
    if (start >= totalNum) {
        blockLength = 0;
    } else if (start + blockFactor > totalNum) {
        blockLength = totalNum - start;
    }
    blockLength_ = blockLength;

    const int64_t elemPerBlock = ElemPerBlock<T>();
    int64_t ubLength = tilingData->ubFactor;
    if (ubLength == 0) {
        ubLength = elemPerBlock;
    }
    ubLength = (ubLength / elemPerBlock) * elemPerBlock;
    if (ubLength == 0) {
        ubLength = elemPerBlock;
    }
    const int64_t blockAligned = ((blockLength_ + elemPerBlock - 1) / elemPerBlock) * elemPerBlock;
    if (blockLength_ == 0) {
        ubLength = elemPerBlock;
    } else if (ubLength > blockAligned) {
        ubLength = blockAligned;
    }
    ubLength_ = ubLength;

    inputGMX.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x) + start, blockLength_);
    outputGMY.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(y) + start, blockLength_);

    const int64_t tileBytes = ubLength_ * static_cast<int64_t>(sizeof(T));
    const int64_t scratchBytes = ubLength_ * ScratchFloatNum<T>() * static_cast<int64_t>(sizeof(float));
    pipe.InitBuffer(inputQueueX, BUFFER_NUM, static_cast<uint32_t>(tileBytes));
    pipe.InitBuffer(outputQueueY, BUFFER_NUM, static_cast<uint32_t>(tileBytes));
    pipe.InitBuffer(scratchBufA, static_cast<uint32_t>(scratchBytes));
    pipe.InitBuffer(scratchBufB, static_cast<uint32_t>(scratchBytes));
}

template <typename T>
__aicore__ inline void Gelu<T>::CopyIn(int64_t progress, int64_t currentNum)
{
    LocalTensor<T> xLocal = inputQueueX.AllocTensor<T>();
    const int64_t copyBytes = currentNum * static_cast<int64_t>(sizeof(T));
    if (copyBytes % UB_ALIGN_BYTES == 0) {
        const DataCopyParams copyParams(1, static_cast<uint16_t>(copyBytes / UB_ALIGN_BYTES), 0, 0);
        DataCopy(xLocal, inputGMX[progress], copyParams);
    } else {
        const DataCopyExtParams copyParams(1, static_cast<uint32_t>(copyBytes), 0, 0, 0);
        const DataCopyPadExtParams<T> padParams(true, 0, 0, static_cast<T>(0));
        DataCopyPad(xLocal, inputGMX[progress], copyParams, padParams);
    }
    inputQueueX.EnQue(xLocal);
}

template <typename T>
__aicore__ inline void Gelu<T>::CopyOut(int64_t progress, int64_t currentNum)
{
    LocalTensor<T> yLocal = outputQueueY.DeQue<T>();
    const int64_t copyBytes = currentNum * static_cast<int64_t>(sizeof(T));
    if (copyBytes % UB_ALIGN_BYTES == 0) {
        const DataCopyParams copyParams(1, static_cast<uint16_t>(copyBytes / UB_ALIGN_BYTES), 0, 0);
        DataCopy(outputGMY[progress], yLocal, copyParams);
    } else {
        const DataCopyExtParams copyParams(1, static_cast<uint32_t>(copyBytes), 0, 0, 0);
        DataCopyPad(outputGMY[progress], yLocal, copyParams);
    }
    outputQueueY.FreeTensor(yLocal);
}

template <typename T>
__aicore__ inline void Gelu<T>::Compute(int64_t currentNum, bool useSecond)
{
    LocalTensor<T> xLocal = inputQueueX.DeQue<T>();
    LocalTensor<T> yLocal = outputQueueY.AllocTensor<T>();

    TBuf<TPosition::VECCALC>& scratchBuf = useSecond ? scratchBufB : scratchBufA;
    LocalTensor<float> scratch = scratchBuf.Get<float>();
    const int64_t stride = ubLength_;
    const uint32_t num = static_cast<uint32_t>(currentNum);

    LocalTensor<float> inF;
    LocalTensor<float> sf;
    LocalTensor<float> ef;
    LocalTensor<float> df;
    if constexpr (sizeof(T) == sizeof(float)) {
        inF = xLocal;
        sf = scratch[0];
        ef = scratch[stride];
        df = scratch[2 * stride];
    } else {
        inF = scratch[0];
        sf = scratch[stride];
        ef = scratch[2 * stride];
        df = scratch[3 * stride];
        Cast(inF, xLocal, RoundMode::CAST_NONE, num);
    }

    Mul(sf, inF, inF, num);          // x^2
    Mul(sf, sf, inF, num);           // x^3
    Muls(sf, sf, GELU_B, num);       // 0.044715 * x^3
    Add(sf, sf, inF, num);           // x + 0.044715 * x^3
    Muls(sf, sf, GELU_K0, num);      // s = 2 * K1 * (x + 0.044715 * x^3)
    Mins(ef, sf, GELU_ZERO, num);    // min(s, 0)
    Exp(ef, ef, num);                // e = exp(min(s, 0))
    Abs(df, sf, num);                // |s|
    Muls(df, df, GELU_NEG_ONE, num); // -|s|
    Exp(df, df, num);                // exp(-|s|)
    Adds(df, df, GELU_ONE, num);     // d = 1 + exp(-|s|)
    Mul(ef, inF, ef, num);           // x * e
    if constexpr (sizeof(T) == sizeof(float)) {
        Div(yLocal, ef, df, num);    // y = x * e / d
    } else {
        Div(ef, ef, df, num);
        Cast(yLocal, ef, RoundMode::CAST_RINT, num);
    }

    outputQueueY.EnQue(yLocal);
    inputQueueX.FreeTensor(xLocal);
}

template <typename T>
__aicore__ inline void Gelu<T>::Process()
{
    if (blockLength_ == 0) {
        return;
    }
    int64_t offset = 0;
    bool useSecond = false;
    while (offset < blockLength_) {
        int64_t currentNum = blockLength_ - offset;
        if (currentNum > ubLength_) {
            currentNum = ubLength_;
        }
        CopyIn(offset, currentNum);
        Compute(currentNum, useSecond);
        CopyOut(offset, currentNum);
        offset += currentNum;
        useSecond = !useSecond;
    }
}

} // namespace NsGelu
#endif // GELU_H
