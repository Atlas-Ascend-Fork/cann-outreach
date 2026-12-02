/*!
 * \file sqrt.h
 * \brief Sqrt 算子 kernel 类定义
 */

#ifndef SQRT_H
#define SQRT_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "sqrt_tiling_data.h"
#include "sqrt_tiling_key.h"

namespace NsSqrt {

using namespace AscendC;

constexpr int32_t BUFFER_NUM = 2;

template <typename T>
class Sqrt {
public:
    __aicore__ inline Sqrt(){};

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, const SqrtTilingData* tilingData);
    __aicore__ inline void Process();

private:
    __aicore__ inline void CopyIn(int64_t progress, int64_t currentNum);
    __aicore__ inline void CopyOut(int64_t progress, int64_t currentNum);
    __aicore__ inline void Compute(int64_t currentNum);

private:
    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueueX;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outputQueueY;

    GlobalTensor<T> inputGMX;
    GlobalTensor<T> outputGMY;

    TBuf<QuePosition::VECCALC> computeBuffer;
    TBuf<QuePosition::VECCALC> positiveMaskBuffer;
    int64_t blockLength_ = 0;
    int64_t ubLength_ = 0;
};

// Each core owns an aligned, non-overlapping slice of the flat tensor.
template <typename T>
__aicore__ inline void Sqrt<T>::Init(GM_ADDR x, GM_ADDR y, const SqrtTilingData* tilingData)
{
    const int64_t offset = static_cast<int64_t>(GetBlockIdx()) * tilingData->blockFactor;
    const int64_t remaining = tilingData->totalNum - offset;
    blockLength_ = remaining > 0 ? (remaining < tilingData->blockFactor ? remaining : tilingData->blockFactor) : 0;
    ubLength_ = tilingData->ubFactor;
    inputGMX.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x) + offset, blockLength_);
    outputGMY.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(y) + offset, blockLength_);
    pipe.InitBuffer(inputQueueX, BUFFER_NUM, ubLength_ * sizeof(T));
    pipe.InitBuffer(outputQueueY, BUFFER_NUM, ubLength_ * sizeof(T));
    if constexpr (sizeof(T) == sizeof(half)) {
        pipe.InitBuffer(computeBuffer, ubLength_ * sizeof(float));
    }
    pipe.InitBuffer(positiveMaskBuffer, ((ubLength_ + 255) / 256) * 32);
}

template <typename T>
__aicore__ inline void Sqrt<T>::CopyIn(int64_t progress, int64_t currentNum)
{
    LocalTensor<T> input = inputQueueX.AllocTensor<T>();
    DataCopyExtParams copy{1, static_cast<uint32_t>(currentNum * sizeof(T)), 0, 0, 0};
    DataCopyPadExtParams<T> padding{false, 0, 0, 0};
    DataCopyPad(input, inputGMX[progress], copy, padding);
    inputQueueX.EnQue(input);
}

template <typename T>
__aicore__ inline void Sqrt<T>::Compute(int64_t currentNum)
{
    LocalTensor<T> input = inputQueueX.DeQue<T>();
    LocalTensor<T> output = outputQueueY.AllocTensor<T>();
    LocalTensor<uint8_t> positive = positiveMaskBuffer.Get<uint8_t>();
    // CompareScalar's count is aligned to one 256-byte FP32 vector.
    const uint32_t calcCount = static_cast<uint32_t>(((currentNum + 63) / 64) * 64);
    if constexpr (sizeof(T) == sizeof(half)) {
        LocalTensor<float> work = computeBuffer.Get<float>();
        Duplicate(work, 1.0F, calcCount);
        Cast(work, input, RoundMode::CAST_NONE, currentNum);
        CompareScalar(positive, work, 0.0F, CMPMODE::GT, calcCount);
        Select(work, positive, work, 1.0F, SELMODE::VSEL_TENSOR_SCALAR_MODE, calcCount);
        AscendC::Sqrt(work, work, calcCount);
        Select(work, positive, work, 0.0F, SELMODE::VSEL_TENSOR_SCALAR_MODE, calcCount);
        Cast(output, work, RoundMode::CAST_RINT, currentNum);
    } else {
        Duplicate(output, 1.0F, calcCount);
        Adds(output, input, 0.0F, currentNum);
        CompareScalar(positive, output, 0.0F, CMPMODE::GT, calcCount);
        Select(output, positive, output, 1.0F, SELMODE::VSEL_TENSOR_SCALAR_MODE, calcCount);
        AscendC::Sqrt(output, output, calcCount);
        Select(output, positive, output, 0.0F, SELMODE::VSEL_TENSOR_SCALAR_MODE, calcCount);
    }
    outputQueueY.EnQue(output);
    inputQueueX.FreeTensor(input);
}

template <typename T>
__aicore__ inline void Sqrt<T>::CopyOut(int64_t progress, int64_t currentNum)
{
    LocalTensor<T> output = outputQueueY.DeQue<T>();
    DataCopyExtParams copy{1, static_cast<uint32_t>(currentNum * sizeof(T)), 0, 0, 0};
    DataCopyPad(outputGMY[progress], output, copy);
    outputQueueY.FreeTensor(output);
}

template <typename T>
__aicore__ inline void Sqrt<T>::Process()
{
    for (int64_t offset = 0; offset < blockLength_; offset += ubLength_) {
        const int64_t remaining = blockLength_ - offset;
        const int64_t currentNum = remaining < ubLength_ ? remaining : ubLength_;
        CopyIn(offset, currentNum);
        Compute(currentNum);
        CopyOut(offset, currentNum);
    }
}

} // namespace NsSqrt
#endif // SQRT_H
