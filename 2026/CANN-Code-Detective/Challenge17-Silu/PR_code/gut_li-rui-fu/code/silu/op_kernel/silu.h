/*!
 * \file silu.h
 * \brief Silu 算子 kernel 类定义
 *
 * 逐元素计算 y = x * sigmoid(x) = x / (1 + exp(-x))。
 * fp16 输入在 UB 内转换为 fp32 计算后再 round-to-nearest-even 转回 fp16，保证精度。
 * 多核切分：每个核负责连续的 blockFactor 个元素，核内按 ubFactor 循环搬运/计算。
 */

#ifndef SILU_H
#define SILU_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "silu_tiling_data.h"
#include "silu_tiling_key.h"

namespace NsSilu {

using namespace AscendC;

constexpr int32_t BUFFER_NUM = 2;
constexpr int64_t UB_BLOCK_BYTES = 32;
// fp32 中间计算需要的临时 UB 块数量：x / denom / y
constexpr int64_t TMP_FLOAT_NUM = 3;

template <typename T>
class Silu {
public:
    __aicore__ inline Silu(){};

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, const SiluTilingData* tilingData);
    __aicore__ inline void Process();

private:
    __aicore__ inline void CopyIn(int64_t progress, int64_t currentNum);
    __aicore__ inline void CopyOut(int64_t progress, int64_t currentNum);
    __aicore__ inline void Compute(int64_t currentNum);

private:
    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueueX;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outputQueueY;
    TBuf<TPosition::VECCALC> tmpBufX;
    TBuf<TPosition::VECCALC> tmpBufDenom;
    TBuf<TPosition::VECCALC> tmpBufY;

    GlobalTensor<T> inputGMX;
    GlobalTensor<T> outputGMY;

    int64_t blockLength_ = 0;
    int64_t ubLength_ = 0;
    int64_t coreLength_ = 0;
};

template <typename T>
__aicore__ inline void Silu<T>::Init(GM_ADDR x, GM_ADDR y, const SiluTilingData* tilingData)
{
    blockLength_ = tilingData->blockFactor;
    ubLength_ = tilingData->ubFactor;
    if (blockLength_ <= 0) {
        blockLength_ = 1;
    }
    if (ubLength_ <= 0) {
        ubLength_ = 1;
    }

    const int64_t gmOffset = static_cast<int64_t>(GetBlockIdx()) * blockLength_;
    const int64_t remain = tilingData->totalNum - gmOffset;
    coreLength_ = (remain > blockLength_) ? blockLength_ : ((remain > 0) ? remain : 0);

    const int64_t bufferLength = (coreLength_ > 0) ? coreLength_ : 1;
    inputGMX.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x) + gmOffset, bufferLength);
    outputGMY.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(y) + gmOffset, bufferLength);

    const uint32_t bufferBytes = static_cast<uint32_t>(ubLength_ * static_cast<int64_t>(sizeof(T)));
    pipe.InitBuffer(inputQueueX, BUFFER_NUM, bufferBytes);
    pipe.InitBuffer(outputQueueY, BUFFER_NUM, bufferBytes);

    const uint32_t tmpBytes = static_cast<uint32_t>(ubLength_ * static_cast<int64_t>(sizeof(float)));
    pipe.InitBuffer(tmpBufX, tmpBytes);
    pipe.InitBuffer(tmpBufDenom, tmpBytes);
    pipe.InitBuffer(tmpBufY, tmpBytes);
}

template <typename T>
__aicore__ inline void Silu<T>::CopyIn(int64_t progress, int64_t currentNum)
{
    LocalTensor<T> xLocal = inputQueueX.AllocTensor<T>();

    const int64_t offset = progress * ubLength_;
    const uint32_t byteNum = static_cast<uint32_t>(currentNum * static_cast<int64_t>(sizeof(T)));
    if (byteNum % UB_BLOCK_BYTES == 0) {
        DataCopyParams copyParams{1, static_cast<uint16_t>(byteNum / UB_BLOCK_BYTES), 0, 0};
        DataCopy(xLocal, inputGMX[offset], copyParams);
    } else {
        DataCopyPadExtParams<T> padParams;
        DataCopyExtParams copyParams{1, byteNum, 0, 0, 0};
        DataCopyPad(xLocal, inputGMX[offset], copyParams, padParams);
    }

    inputQueueX.EnQue(xLocal);
}

template <typename T>
__aicore__ inline void Silu<T>::Compute(int64_t currentNum)
{
    LocalTensor<T> xLocal = inputQueueX.DeQue<T>();
    LocalTensor<T> yLocal = outputQueueY.AllocTensor<T>();

    const int32_t calCount = static_cast<int32_t>(currentNum);
    if constexpr (sizeof(T) == sizeof(half)) {
        LocalTensor<float> xFloat = tmpBufX.Get<float>();
        LocalTensor<float> denom = tmpBufDenom.Get<float>();
        LocalTensor<float> yFloat = tmpBufY.Get<float>();
        Cast(xFloat, xLocal, RoundMode::CAST_NONE, calCount);
        Muls(denom, xFloat, -1.0f, calCount);
        Exp(denom, denom, calCount);
        Adds(denom, denom, 1.0f, calCount);
        Div(yFloat, xFloat, denom, calCount);
        Cast(yLocal, yFloat, RoundMode::CAST_RINT, calCount);
    } else {
        LocalTensor<float> denom = tmpBufDenom.Get<float>();
        Muls(denom, xLocal, -1.0f, calCount);
        Exp(denom, denom, calCount);
        Adds(denom, denom, 1.0f, calCount);
        Div(yLocal, xLocal, denom, calCount);
    }

    outputQueueY.EnQue(yLocal);
    inputQueueX.FreeTensor(xLocal);
}

template <typename T>
__aicore__ inline void Silu<T>::CopyOut(int64_t progress, int64_t currentNum)
{
    LocalTensor<T> yLocal = outputQueueY.DeQue<T>();

    const int64_t offset = progress * ubLength_;
    const uint32_t byteNum = static_cast<uint32_t>(currentNum * static_cast<int64_t>(sizeof(T)));
    if (byteNum % UB_BLOCK_BYTES == 0) {
        DataCopyParams copyParams{1, static_cast<uint16_t>(byteNum / UB_BLOCK_BYTES), 0, 0};
        DataCopy(outputGMY[offset], yLocal, copyParams);
    } else {
        DataCopyExtParams copyParams{1, byteNum, 0, 0, 0};
        DataCopyPad(outputGMY[offset], yLocal, copyParams);
    }

    outputQueueY.FreeTensor(yLocal);
}

template <typename T>
__aicore__ inline void Silu<T>::Process()
{
    if (coreLength_ <= 0) {
        return;
    }
    const int64_t loopCount = (coreLength_ + ubLength_ - 1) / ubLength_;
    for (int64_t i = 0; i < loopCount; ++i) {
        const int64_t currentNum = (i == loopCount - 1) ? (coreLength_ - i * ubLength_) : ubLength_;
        CopyIn(i, currentNum);
        Compute(currentNum);
        CopyOut(i, currentNum);
    }
}

} // namespace NsSilu
#endif // SILU_H
