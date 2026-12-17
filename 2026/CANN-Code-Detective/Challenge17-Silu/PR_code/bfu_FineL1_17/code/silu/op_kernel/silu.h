/*!
 * \file silu.h
 * \brief Silu operator kernel implementation.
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

// Queue depth is selected together with the host-side UB tiling configuration.
constexpr int32_t BUFFER_NUM = static_cast<int32_t>(SILU_BUFFER_NUM);

template <typename T>
class Silu {
public:
    __aicore__ inline Silu() = default;

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, const SiluTilingData* tilingData, TPipe* pipeIn);
    __aicore__ inline void Process();

private:
    __aicore__ inline void CopyIn(uint32_t progress, uint32_t currentNum);
    __aicore__ inline void Compute(uint32_t currentNum);
    __aicore__ inline void CopyOut(uint32_t progress, uint32_t currentNum);

private:
    TPipe* pipe_ = nullptr;
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueueX;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outputQueueY;

    // Sigmoid's high-level API requires a temporary UB buffer. The host side
    // queries its required size with GetSigmoidMaxMinTmpSize.
    TBuf<TPosition::VECCALC> sigmoidTmpBuf;

    // FP16 inputs are promoted to FP32 for the whole calculation so that the
    // result is rounded only once, when it is cast back to FP16.
    TBuf<TPosition::VECCALC> xFloatBuf;
    TBuf<TPosition::VECCALC> yFloatBuf;

    GlobalTensor<T> inputGMX;
    GlobalTensor<T> outputGMY;

    uint32_t totalNum_ = 0;
    uint32_t blockLength_ = 0;
    uint32_t ubLength_ = 0;
    uint32_t tmpBufferSize_ = 0;
};

template <typename T>
__aicore__ inline void Silu<T>::Init(GM_ADDR x, GM_ADDR y, const SiluTilingData* tilingData, TPipe* pipeIn)
{
    pipe_ = pipeIn;
    totalNum_ = tilingData->totalNum;
    blockLength_ = tilingData->blockFactor;
    ubLength_ = tilingData->ubFactor;
    tmpBufferSize_ = tilingData->tmpBufferSize;

    inputGMX.SetGlobalBuffer((__gm__ T*)x);
    outputGMY.SetGlobalBuffer((__gm__ T*)y);

    pipe_->InitBuffer(inputQueueX, BUFFER_NUM, static_cast<uint32_t>(ubLength_ * sizeof(T)));
    pipe_->InitBuffer(outputQueueY, BUFFER_NUM, static_cast<uint32_t>(ubLength_ * sizeof(T)));

    if (tmpBufferSize_ > 0) {
        pipe_->InitBuffer(sigmoidTmpBuf, tmpBufferSize_);
    }

    if constexpr (std::is_same<T, half>::value) {
        pipe_->InitBuffer(xFloatBuf, static_cast<uint32_t>(ubLength_ * sizeof(float)));
        pipe_->InitBuffer(yFloatBuf, static_cast<uint32_t>(ubLength_ * sizeof(float)));
    }
}

template <typename T>
__aicore__ inline void Silu<T>::CopyIn(uint32_t progress, uint32_t currentNum)
{
    LocalTensor<T> xLocal = inputQueueX.AllocTensor<T>();
    DataCopy(xLocal, inputGMX[progress], static_cast<uint32_t>(currentNum));
    inputQueueX.EnQue(xLocal);
}

template <typename T>
__aicore__ inline void Silu<T>::Compute(uint32_t currentNum)
{
    LocalTensor<T> xLocal = inputQueueX.DeQue<T>();
    LocalTensor<T> yLocal = outputQueueY.AllocTensor<T>();
    const uint32_t count = static_cast<uint32_t>(currentNum);

    if constexpr (std::is_same<T, half>::value) {
        // FP16 path: calculate in FP32 to avoid rounding the sigmoid result
        // to FP16 before the final multiplication.
        LocalTensor<float> xFloat = xFloatBuf.Get<float>();
        LocalTensor<float> yFloat = yFloatBuf.Get<float>();
        Cast(xFloat, xLocal, RoundMode::CAST_NONE, count);

        if (tmpBufferSize_ > 0) {
            LocalTensor<uint8_t> sharedTmp = sigmoidTmpBuf.Get<uint8_t>();
            Sigmoid<float, false>(yFloat, xFloat, sharedTmp, count);
        } else {
            Sigmoid<float, false>(yFloat, xFloat, count);
        }

        // Reuse the Sigmoid destination as the Mul destination.
        Mul(yFloat, yFloat, xFloat, count);
        Cast(yLocal, yFloat, RoundMode::CAST_NONE, count);
    } else {
        // FP32 path: Sigmoid + in-place Mul, with no extra output tensor.
        if (tmpBufferSize_ > 0) {
            LocalTensor<uint8_t> sharedTmp = sigmoidTmpBuf.Get<uint8_t>();
            Sigmoid<T, false>(yLocal, xLocal, sharedTmp, count);
        } else {
            Sigmoid<T, false>(yLocal, xLocal, count);
        }
        Mul(yLocal, yLocal, xLocal, count);
    }

    outputQueueY.EnQue(yLocal);
    inputQueueX.FreeTensor(xLocal);
}

template <typename T>
__aicore__ inline void Silu<T>::CopyOut(uint32_t progress, uint32_t currentNum)
{
    LocalTensor<T> yLocal = outputQueueY.DeQue<T>();
    DataCopy(outputGMY[progress], yLocal, static_cast<uint32_t>(currentNum));
    outputQueueY.FreeTensor(yLocal);
}

template <typename T>
__aicore__ inline void Silu<T>::Process()
{
    if (blockLength_ == 0 || ubLength_ == 0) {
        return;
    }

    // Keep the strided logical-block loop for the single-block kernel UT.
    // Production tiling normally launches exactly blockDim == logicalBlockNum,
    // so each AIV executes one logical block.
    const uint32_t runtimeBlockIdx = GetBlockIdx();
    const uint32_t runtimeBlockNum = GetBlockNum();
    if (runtimeBlockNum == 0) {
        return;
    }

    const uint32_t logicalBlockNum = (totalNum_ + blockLength_ - 1U) / blockLength_;
    for (uint32_t logicalBlock = runtimeBlockIdx; logicalBlock < logicalBlockNum;
         logicalBlock += runtimeBlockNum) {
        const uint32_t blockOffset = logicalBlock * blockLength_;
        const uint32_t blockRemain = totalNum_ - blockOffset;
        const uint32_t currentBlockNum = (blockRemain < blockLength_) ? blockRemain : blockLength_;

        for (uint32_t progress = 0; progress < currentBlockNum; progress += ubLength_) {
            const uint32_t remain = currentBlockNum - progress;
            const uint32_t currentNum = (remain < ubLength_) ? remain : ubLength_;
            const uint32_t globalOffset = blockOffset + progress;

            CopyIn(globalOffset, currentNum);
            Compute(currentNum);
            CopyOut(globalOffset, currentNum);
        }
    }
}

} // namespace NsSilu

#endif // SILU_H
