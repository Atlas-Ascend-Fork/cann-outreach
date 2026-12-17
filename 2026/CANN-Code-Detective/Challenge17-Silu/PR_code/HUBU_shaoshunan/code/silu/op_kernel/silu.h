/*!
 * \file silu.h
 * \brief Silu 算子 kernel 类定义
 */

#ifndef SILU_H
#define SILU_H

#include <type_traits>
#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "silu_tiling_data.h"
#include "silu_tiling_key.h"

namespace NsSilu {

using namespace AscendC;

constexpr int32_t BUFFER_NUM = 2;
constexpr int32_t UB_ALIGN_BYTES = 32;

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
    // fp16 场景下的 float 中间计算 buffer（x 的 float 副本 + sigmoid 结果）
    TBuf<TPosition::VECCALC> calcBuf;

    GlobalTensor<T> inputGMX;
    GlobalTensor<T> outputGMY;

    int64_t blockLength_ = 0;
    int64_t blockOffset_ = 0;
    int64_t ubLength_ = 0;
};

template <typename T>
__aicore__ inline void Silu<T>::Init(GM_ADDR x, GM_ADDR y, const SiluTilingData* tilingData)
{
    const int64_t blockIdx = static_cast<int64_t>(AscendC::GetBlockIdx());
    blockOffset_ = blockIdx * tilingData->blockFactor;
    blockLength_ = tilingData->totalNum - blockOffset_;
    if (blockLength_ > tilingData->blockFactor) {
        blockLength_ = tilingData->blockFactor;
    }
    if (blockLength_ < 0) {
        blockLength_ = 0;
    }

    ubLength_ = tilingData->ubFactor;
    if (ubLength_ <= 0) {
        ubLength_ = 1;
    }

    // 防御性限制：单次 UB 循环长度不能超过 UB 可容纳的分块大小
    constexpr int64_t kUbTotalBytes = 192 * 1024;
    constexpr int64_t kUbReservedBytes = 1024;
    int64_t perElemBytes = 2 * BUFFER_NUM * static_cast<int64_t>(sizeof(T));
    if constexpr (std::is_same<T, half>::value) {
        perElemBytes += 2 * static_cast<int64_t>(sizeof(float));
    }
    int64_t maxUbElems = (kUbTotalBytes - kUbReservedBytes) / perElemBytes;
    const int64_t alignElems = UB_ALIGN_BYTES / static_cast<int64_t>(sizeof(T));
    maxUbElems = maxUbElems / alignElems * alignElems;
    if (ubLength_ > maxUbElems) {
        ubLength_ = maxUbElems;
    }

    inputGMX.SetGlobalBuffer((__gm__ T*)x, tilingData->totalNum);
    outputGMY.SetGlobalBuffer((__gm__ T*)y, tilingData->totalNum);

    uint32_t bufferSize = static_cast<uint32_t>(ubLength_ * sizeof(T));
    bufferSize = static_cast<uint32_t>((bufferSize + UB_ALIGN_BYTES - 1) / UB_ALIGN_BYTES * UB_ALIGN_BYTES);
    pipe.InitBuffer(inputQueueX, BUFFER_NUM, bufferSize);
    pipe.InitBuffer(outputQueueY, BUFFER_NUM, bufferSize);
    if constexpr (std::is_same<T, half>::value) {
        pipe.InitBuffer(calcBuf, static_cast<uint32_t>(2 * ubLength_ * sizeof(float)));
    }
}

template <typename T>
__aicore__ inline void Silu<T>::CopyIn(int64_t progress, int64_t currentNum)
{
    const int64_t offset = blockOffset_ + progress * ubLength_;
    const DataCopyExtParams copyParams{1, static_cast<uint32_t>(currentNum * sizeof(T)), 0, 0, 0};
    const DataCopyPadExtParams<T> padParams{false, 0, 0, static_cast<T>(0)};

    LocalTensor<T> xLocal = inputQueueX.AllocTensor<T>();
    DataCopyPad(xLocal, inputGMX[offset], copyParams, padParams);
    inputQueueX.EnQue<T>(xLocal);
}

template <typename T>
__aicore__ inline void Silu<T>::Compute(int64_t currentNum)
{
    const int32_t count = static_cast<int32_t>(currentNum);
    LocalTensor<T> xLocal = inputQueueX.DeQue<T>();
    LocalTensor<T> yLocal = outputQueueY.AllocTensor<T>();

    if constexpr (std::is_same<T, float>::value) {
        // 输出 Tensor 复用为中间结果：y = 1 / (1 + exp(-x))，再乘回 x
        // Div 相比 Reciprocal 精度更高，保证 1e-4 量级的数值校验通过
        Muls(yLocal, xLocal, -1.0f, count);
        Exp(yLocal, yLocal, count);
        Adds(yLocal, yLocal, 1.0f, count);
        Div(yLocal, xLocal, yLocal, count);
    } else {
        // fp16 使用 float 中间计算，避免 half 精度损失
        LocalTensor<float> xfLocal = calcBuf.GetWithOffset<float>(ubLength_, 0);
        LocalTensor<float> sigmoidLocal =
            calcBuf.GetWithOffset<float>(ubLength_, ubLength_ * static_cast<int64_t>(sizeof(float)));
        Cast(xfLocal, xLocal, RoundMode::CAST_NONE, count);
        Muls(sigmoidLocal, xfLocal, -1.0f, count);
        Exp(sigmoidLocal, sigmoidLocal, count);
        Adds(sigmoidLocal, sigmoidLocal, 1.0f, count);
        Div(sigmoidLocal, xfLocal, sigmoidLocal, count);
        Cast(yLocal, sigmoidLocal, RoundMode::CAST_NONE, count);
    }

    outputQueueY.EnQue<T>(yLocal);
    inputQueueX.FreeTensor(xLocal);
}

template <typename T>
__aicore__ inline void Silu<T>::CopyOut(int64_t progress, int64_t currentNum)
{
    const int64_t offset = blockOffset_ + progress * ubLength_;
    LocalTensor<T> yLocal = outputQueueY.DeQue<T>();
    const DataCopyExtParams copyParams{1, static_cast<uint32_t>(currentNum * sizeof(T)), 0, 0, 0};
    DataCopyPad(outputGMY[offset], yLocal, copyParams);
    outputQueueY.FreeTensor(yLocal);
}

template <typename T>
__aicore__ inline void Silu<T>::Process()
{
    if (blockLength_ <= 0) {
        return;
    }
    const int64_t loopCount = (blockLength_ + ubLength_ - 1) / ubLength_;
    for (int64_t i = 0; i < loopCount; i++) {
        const int64_t currentNum = (i == loopCount - 1) ? (blockLength_ - ubLength_ * i) : ubLength_;
        CopyIn(i, currentNum);
        Compute(currentNum);
        CopyOut(i, currentNum);
    }
}

} // namespace NsSilu
#endif // SILU_H
