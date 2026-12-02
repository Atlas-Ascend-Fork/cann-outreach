/*!
 * \file leakyrelu.h
 * \brief Leakyrelu 算子 kernel 类定义
 */

#ifndef LEAKYRELU_H
#define LEAKYRELU_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "leakyrelu_tiling_data.h"
#include "leakyrelu_tiling_key.h"

namespace NsLeakyrelu {

using namespace AscendC;

constexpr int32_t BUFFER_NUM = 2;

template <typename T>
class Leakyrelu {
public:
    __aicore__ inline Leakyrelu(){};

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, const LeakyreluTilingData* tilingData);
    __aicore__ inline void Process();

private:
    __aicore__ inline void CopyIn(int64_t progress, int64_t currentNum);
    __aicore__ inline void CopyOut(int64_t progress, int64_t currentNum);
    __aicore__ inline void Compute(int64_t currentNum);
    __aicore__ inline void ComputeFloat(LocalTensor<float> x, LocalTensor<float> y,
        LocalTensor<float> negative, LocalTensor<float> factor, uint32_t count);

private:
    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueueX;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outputQueueY;

    GlobalTensor<T> inputGMX;
    GlobalTensor<T> outputGMY;
    TBuf<QuePosition::VECCALC> inputFp32;
    TBuf<QuePosition::VECCALC> outputFp32;
    TBuf<QuePosition::VECCALC> factorFp32;

    int64_t blockLength_ = 0;
    int64_t ubLength_ = 0;
    float negativeSlope_ = 0.01f;
};

template <typename T>
__aicore__ inline void Leakyrelu<T>::Init(GM_ADDR x, GM_ADDR y, const LeakyreluTilingData* tilingData)
{
    blockLength_ = 0;
    ubLength_ = 0;
    constexpr int64_t DATA_BLOCK_BYTES = 32;
    if (tilingData == nullptr || tilingData->totalNum <= 0 || tilingData->blockFactor <= 0 ||
        tilingData->ubFactor <= 0 || tilingData->ubFactor % (DATA_BLOCK_BYTES / sizeof(T)) != 0) {
        return;
    }
    // Validate the block index before multiplication, including malformed tiling input.
    if (static_cast<int64_t>(GetBlockIdx()) > (tilingData->totalNum - 1) / tilingData->blockFactor) {
        return;
    }
    const int64_t offset = static_cast<int64_t>(GetBlockIdx()) * tilingData->blockFactor;
    if (offset >= tilingData->totalNum) {
        return;
    }
    const int64_t remaining = tilingData->totalNum - offset;
    blockLength_ = remaining < tilingData->blockFactor ? remaining : tilingData->blockFactor;
    ubLength_ = tilingData->ubFactor;
    negativeSlope_ = tilingData->negativeSlope;
    inputGMX.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x) + offset, blockLength_);
    outputGMY.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(y) + offset, blockLength_);
    pipe.InitBuffer(inputQueueX, BUFFER_NUM, ubLength_ * sizeof(T));
    pipe.InitBuffer(outputQueueY, BUFFER_NUM, ubLength_ * sizeof(T));
    pipe.InitBuffer(inputFp32, ubLength_ * sizeof(float));
    pipe.InitBuffer(factorFp32, ubLength_ * sizeof(float));
    if constexpr (sizeof(T) == sizeof(half)) {
        pipe.InitBuffer(outputFp32, ubLength_ * sizeof(float));
    }
}

template <typename T>
__aicore__ inline void Leakyrelu<T>::CopyIn(int64_t progress, int64_t currentNum)
{
    LocalTensor<T> xLocal = inputQueueX.AllocTensor<T>();
    const uint32_t bytes = static_cast<uint32_t>(currentNum * sizeof(T));
    DataCopyExtParams params{1, bytes, 0, 0, 0};
    DataCopyPadExtParams<T> padding{true, 0, 0, static_cast<T>(0)};
    DataCopyPad(xLocal, inputGMX[progress], params, padding);
    inputQueueX.EnQue(xLocal);
}

template <typename T>
__aicore__ inline void Leakyrelu<T>::Compute(int64_t currentNum)
{
    LocalTensor<T> xLocal = inputQueueX.DeQue<T>();
    LocalTensor<T> yLocal = outputQueueY.AllocTensor<T>();
    const uint32_t count = static_cast<uint32_t>(currentNum);
    LocalTensor<float> temporary = inputFp32.Get<float>();
    LocalTensor<float> factor = factorFp32.Get<float>();
    if constexpr (sizeof(T) == sizeof(half)) {
        LocalTensor<float> result = outputFp32.Get<float>();
        Cast(temporary, xLocal, RoundMode::CAST_NONE, count);
        ComputeFloat(temporary, result, temporary, factor, count);
        Cast(yLocal, result, RoundMode::CAST_RINT, count);
    } else {
        ComputeFloat(xLocal, yLocal, temporary, factor, count);
    }
    outputQueueY.EnQue(yLocal);
    inputQueueX.FreeTensor(xLocal);
}

template <typename T>
__aicore__ inline void Leakyrelu<T>::ComputeFloat(LocalTensor<float> x, LocalTensor<float> y,
    LocalTensor<float> negative, LocalTensor<float> factor, uint32_t count)
{
    Duplicate(factor, 0.0f, count);
    Max(y, x, factor, count);
    Min(negative, x, factor, count);
    Duplicate(factor, negativeSlope_, count);
    Mul(negative, negative, factor, count);
    Add(y, y, negative, count);
}

template <typename T>
__aicore__ inline void Leakyrelu<T>::CopyOut(int64_t progress, int64_t currentNum)
{
    LocalTensor<T> yLocal = outputQueueY.DeQue<T>();
    const uint32_t bytes = static_cast<uint32_t>(currentNum * sizeof(T));
    DataCopyExtParams params{1, bytes, 0, 0, 0};
    DataCopyPad(outputGMY[progress], yLocal, params);
    outputQueueY.FreeTensor(yLocal);
}

template <typename T>
__aicore__ inline void Leakyrelu<T>::Process()
{
    if (ubLength_ <= 0 || blockLength_ <= 0) {
        return;
    }
    for (int64_t offset = 0; offset < blockLength_;) {
        const int64_t remaining = blockLength_ - offset;
        const int64_t currentNum = remaining < ubLength_ ? remaining : ubLength_;
        CopyIn(offset, currentNum);
        Compute(currentNum);
        CopyOut(offset, currentNum);
        offset += currentNum;
    }
}

} // namespace NsLeakyrelu
#endif // LEAKYRELU_H
