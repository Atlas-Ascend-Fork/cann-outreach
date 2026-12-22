/*!
 * \file gelu.h
 * \brief Gelu 算子 kernel 类定义
 */

#ifndef GELU_H
#define GELU_H

#include "kernel_operator.h"
#include <limits>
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

    __aicore__ inline void Init(GM_ADDR input, GM_ADDR y, const GeluTilingData* tilingData);
    __aicore__ inline void Process();

private:
    __aicore__ inline void CopyIn(int64_t progress, int64_t currentNum);
    __aicore__ inline void CopyOut(int64_t progress, int64_t currentNum);
    __aicore__ inline void Compute(int64_t currentNum);
    __aicore__ inline void ComputeFloat(LocalTensor<float> y, LocalTensor<float> x,
                                       LocalTensor<float> polynomial, uint32_t count);

private:
    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueueX;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outputQueueY;

    TBuf<QuePosition::VECCALC> floatBuffer;

    GlobalTensor<T> inputGMX;
    GlobalTensor<T> outputGMY;

    int64_t blockLength_ = 0;
    int64_t ubLength_ = 0;
};

template <typename T>
__aicore__ inline void Gelu<T>::Init(GM_ADDR input, GM_ADDR y, const GeluTilingData* tilingData)
{
    blockLength_ = 0;
    ubLength_ = 0;
    if (tilingData == nullptr) {
        AscendC::Trap();
        return;
    }
    if (tilingData->totalNum < 0 ||
        tilingData->totalNum > std::numeric_limits<int64_t>::max() / static_cast<int64_t>(sizeof(T)) ||
        tilingData->blockFactor <= 0 ||
        tilingData->blockFactor % GeluConfig::BLOCK_ALIGN_ELEMENTS != 0 ||
        tilingData->ubFactor <= 0 || tilingData->ubFactor > GeluConfig::MAX_TILE_ELEMENTS ||
        tilingData->ubFactor % (GeluConfig::VECTOR_ALIGN_BYTES / sizeof(T)) != 0) {
        AscendC::Trap();
        return;
    }
    if (tilingData->totalNum == 0) {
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
    inputGMX.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(input) + offset, blockLength_);
    outputGMY.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(y) + offset, blockLength_);
    pipe.InitBuffer(inputQueueX, BUFFER_NUM, ubLength_ * sizeof(T));
    pipe.InitBuffer(outputQueueY, BUFFER_NUM, ubLength_ * sizeof(T));
    // FP32: polynomial only. FP16: separate FP32 x, y and polynomial buffers.
    constexpr int32_t floatVectors = sizeof(T) == sizeof(half) ? 3 : 1;
    pipe.InitBuffer(floatBuffer, floatVectors * ubLength_ * sizeof(float));
}

template <typename T>
__aicore__ inline void Gelu<T>::CopyIn(int64_t progress, int64_t currentNum)
{
    LocalTensor<T> inputLocal = inputQueueX.AllocTensor<T>();
    DataCopyExtParams params{1, static_cast<uint32_t>(currentNum * sizeof(T)), 0, 0, 0};
    DataCopyPadExtParams<T> padding{true, 0, 0, static_cast<T>(0)};
    DataCopyPad(inputLocal, inputGMX[progress], params, padding);
    inputQueueX.EnQue(inputLocal);
}

template <typename T>
__aicore__ inline void Gelu<T>::Compute(int64_t currentNum)
{
    LocalTensor<T> inputLocal = inputQueueX.DeQue<T>();
    LocalTensor<T> yLocal = outputQueueY.AllocTensor<T>();
    const uint32_t count = static_cast<uint32_t>(currentNum);
    if constexpr (sizeof(T) == sizeof(half)) {
        LocalTensor<float> xFloat = floatBuffer.Get<float>();
        LocalTensor<float> yFloat = xFloat[ubLength_];
        LocalTensor<float> polynomial = xFloat[2 * ubLength_];
        Cast(xFloat, inputLocal, RoundMode::CAST_NONE, count);
        ComputeFloat(yFloat, xFloat, polynomial, count);
        Cast(yLocal, yFloat, RoundMode::CAST_ROUND, count);
    } else {
        LocalTensor<float> polynomial = floatBuffer.Get<float>();
        ComputeFloat(yLocal, inputLocal, polynomial, count);
    }
    outputQueueY.EnQue(yLocal);
    inputQueueX.FreeTensor(inputLocal);
}

template <typename T>
__aicore__ inline void Gelu<T>::ComputeFloat(LocalTensor<float> y, LocalTensor<float> x,
                                           LocalTensor<float> polynomial, uint32_t count)
{
    // Let p = sqrt(2/pi) * (x + 0.044715*x^3).
    // (1+tanh(p))/2 == sigmoid(2*p): the same tanh approximation without
    // cancellation in the negative tail. The original x is kept for the last Mul.
    Mul(polynomial, x, x, count);
    Mul(polynomial, polynomial, x, count);
    Muls(polynomial, polynomial, 0.044715f, count);
    Add(polynomial, polynomial, x, count);
    Muls(polynomial, polynomial, 1.5957691216057308f, count);
    AscendC::Sigmoid(y, polynomial, count);
    Mul(y, x, y, count);
}

template <typename T>
__aicore__ inline void Gelu<T>::CopyOut(int64_t progress, int64_t currentNum)
{
    LocalTensor<T> yLocal = outputQueueY.DeQue<T>();
    DataCopyExtParams params{1, static_cast<uint32_t>(currentNum * sizeof(T)), 0, 0, 0};
    DataCopyPad(outputGMY[progress], yLocal, params);
    outputQueueY.FreeTensor(yLocal);
}

template <typename T>
__aicore__ inline void Gelu<T>::Process()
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

} // namespace NsGelu
#endif // GELU_H
