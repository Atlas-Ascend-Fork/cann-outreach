/*!
 * \file silu.h
 * \brief SiLU elementwise kernel implementation
 */

#ifndef SILU_H
#define SILU_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "silu_tiling_data.h"
#include "silu_tiling_key.h"

namespace NsSilu {

using namespace AscendC;

constexpr int32_t BUFFER_NUM = 1;

#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 2201 && !defined(ASCENDC_CPU_DEBUG)
// Compute x / (1 + exp(-x)) in FP32. The denominator dies at the division.
__aicore__ inline void ComputeSiluAligned(const LocalTensor<float>& result, const LocalTensor<float>& input,
                                         int32_t count)
{
    const UnaryRepeatParams unaryParams;
    const BinaryRepeatParams binaryParams;
    SetMaskCount();
    SetVectorMask<float, MaskMode::COUNTER>(0, count);
    Muls<float, false>(result, input, -1.0f, MASK_PLACEHOLDER, 1, unaryParams);
    PipeBarrier<PIPE_V>();
    Exp<float, false>(result, result, MASK_PLACEHOLDER, 1, unaryParams);
    PipeBarrier<PIPE_V>();
    Adds<float, false>(result, result, 1.0f, MASK_PLACEHOLDER, 1, unaryParams);
    PipeBarrier<PIPE_V>();
    Div<float, false>(result, input, result, MASK_PLACEHOLDER, 1, binaryParams);
    SetMaskNorm();
    ResetMask();
}

template <typename T, int32_t FixedCount = 0>
__aicore__ inline void ProcessAlignedTile(GM_ADDR x, GM_ADDR y, int64_t offset, int32_t count)
{
    if constexpr (FixedCount > 0) {
        count = FixedCount;
    }
    InitSocState();
    const uint32_t tileBytes = static_cast<uint32_t>(count) * sizeof(T);
    GlobalTensor<T> inputGm;
    GlobalTensor<T> outputGm;
    inputGm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x) + offset, count);
    outputGm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(y) + offset, count);
    LocalTensor<T> input(TPosition::VECIN, 0, count);
    LocalTensor<T> output(TPosition::VECOUT, tileBytes, count);
    constexpr auto eventId = static_cast<event_t>(0);

    DataCopy(input, inputGm, count);
    SetFlag<HardEvent::MTE2_V>(eventId);
    WaitFlag<HardEvent::MTE2_V>(eventId);
    if constexpr (sizeof(T) == sizeof(half)) {
        LocalTensor<float> inputFp32(TPosition::VECCALC, 2 * tileBytes, count);
        LocalTensor<float> resultFp32(TPosition::VECCALC, 2 * tileBytes + count * sizeof(float), count);
        Cast(inputFp32, input, RoundMode::CAST_NONE, count);
        PipeBarrier<PIPE_V>();
        ComputeSiluAligned(resultFp32, inputFp32, count);
        PipeBarrier<PIPE_V>();
        Cast(output, resultFp32, RoundMode::CAST_RINT, count);
    } else {
        ComputeSiluAligned(output, input, count);
    }
    SetFlag<HardEvent::V_MTE3>(eventId);
    WaitFlag<HardEvent::V_MTE3>(eventId);
    DataCopy(outputGm, output, count);
}
#endif

template <typename T>
class Silu {
public:
    __aicore__ inline Silu() = default;

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, const SiluTilingData* tilingData);
    __aicore__ inline void Process();

private:
    __aicore__ inline void CopyIn(int64_t progress, int64_t currentNum);
    __aicore__ inline void Compute(int64_t currentNum);
    __aicore__ inline void CopyOut(int64_t progress, int64_t currentNum);

    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueueX;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outputQueueY;
    TBuf<QuePosition::VECCALC> fp32Input;
    TBuf<QuePosition::VECCALC> fp32Output;
    GlobalTensor<T> inputGMX;
    GlobalTensor<T> outputGMY;

    int64_t totalNum_ = 0;
    int64_t blockOffset_ = 0;
    int64_t blockLength_ = 0;
    int64_t ubLength_ = 0;
};

template <typename T>
__aicore__ inline void RunSilu(GM_ADDR x, GM_ADDR y, const SiluTilingData* tilingData)
{
#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 2201 && !defined(ASCENDC_CPU_DEBUG)
    constexpr int64_t elementsPerDmaBlock = 32 / sizeof(T);
    const int64_t blockLength = tilingData->blockFactor;
    // Host Tiling checks the UB budget. Every AIV must own one full tile.
    if (blockLength > 0 && blockLength == tilingData->ubFactor && blockLength % elementsPerDmaBlock == 0 &&
        tilingData->totalNum == blockLength * GetBlockNum()) {
        constexpr int32_t regularTileElements = 2048;
        if (blockLength == regularTileElements) {
            ProcessAlignedTile<T, regularTileElements>(x, y, GetBlockIdx() * regularTileElements, regularTileElements);
        } else {
            ProcessAlignedTile<T>(x, y, GetBlockIdx() * blockLength, static_cast<int32_t>(blockLength));
        }
        return;
    }
#endif
    Silu<T> op;
    op.Init(x, y, tilingData);
    op.Process();
}

template <typename T>
__aicore__ inline void Silu<T>::Init(GM_ADDR x, GM_ADDR y, const SiluTilingData* tilingData)
{
    totalNum_ = tilingData->totalNum;
    blockOffset_ = static_cast<int64_t>(GetBlockIdx()) * tilingData->blockFactor;
    if (blockOffset_ < totalNum_) {
        const int64_t remaining = totalNum_ - blockOffset_;
        blockLength_ = tilingData->blockFactor < remaining ? tilingData->blockFactor : remaining;
    } else {
        blockLength_ = 0;
    }
    ubLength_ = tilingData->ubFactor;
    inputGMX.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x), totalNum_);
    outputGMY.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(y), totalNum_);

    if (blockLength_ > 0) {
        pipe.InitBuffer(inputQueueX, BUFFER_NUM, ubLength_ * sizeof(T));
        pipe.InitBuffer(outputQueueY, BUFFER_NUM, ubLength_ * sizeof(T));
        if constexpr (sizeof(T) == sizeof(half)) {
            pipe.InitBuffer(fp32Input, ubLength_ * sizeof(float));
            pipe.InitBuffer(fp32Output, ubLength_ * sizeof(float));
        }
    }
}

template <typename T>
__aicore__ inline void Silu<T>::CopyIn(int64_t progress, int64_t currentNum)
{
    const int64_t offset = blockOffset_ + progress * ubLength_;
    const uint32_t copyBytes = static_cast<uint32_t>(currentNum * sizeof(T));
    LocalTensor<T> inputLocal = inputQueueX.AllocTensor<T>();
    if (copyBytes % 32 == 0) {
        DataCopy(inputLocal, inputGMX[offset], static_cast<uint32_t>(currentNum));
    } else {
        DataCopyExtParams copyParams{1, copyBytes, 0, 0, 0};
        DataCopyPadExtParams<T> padParams{false, 0, 0, static_cast<T>(0)};
        DataCopyPad(inputLocal, inputGMX[offset], copyParams, padParams);
    }
    inputQueueX.EnQue(inputLocal);
}

template <typename T>
__aicore__ inline void Silu<T>::Compute(int64_t currentNum)
{
    LocalTensor<T> inputLocal = inputQueueX.DeQue<T>();
    LocalTensor<T> outputLocal = outputQueueY.AllocTensor<T>();
    const auto count = static_cast<int32_t>(currentNum);
    if constexpr (sizeof(T) == sizeof(half)) {
        LocalTensor<float> x = fp32Input.Get<float>();
        LocalTensor<float> y = fp32Output.Get<float>();
        Cast(x, inputLocal, RoundMode::CAST_NONE, count);
        PipeBarrier<PIPE_V>();
        Sigmoid(y, x, count);
        PipeBarrier<PIPE_V>();
        Mul(y, y, x, count);
        PipeBarrier<PIPE_V>();
        Cast(outputLocal, y, RoundMode::CAST_RINT, count);
    } else {
        Sigmoid(outputLocal, inputLocal, count);
        PipeBarrier<PIPE_V>();
        Mul(outputLocal, outputLocal, inputLocal, count);
    }
    inputQueueX.FreeTensor(inputLocal);
    outputQueueY.EnQue(outputLocal);
}

template <typename T>
__aicore__ inline void Silu<T>::CopyOut(int64_t progress, int64_t currentNum)
{
    const int64_t offset = blockOffset_ + progress * ubLength_;
    const uint32_t copyBytes = static_cast<uint32_t>(currentNum * sizeof(T));
    LocalTensor<T> outputLocal = outputQueueY.DeQue<T>();
    if (copyBytes % 32 == 0) {
        DataCopy(outputGMY[offset], outputLocal, static_cast<uint32_t>(currentNum));
    } else {
        DataCopyExtParams copyParams{1, copyBytes, 0, 0, 0};
        DataCopyPad(outputGMY[offset], outputLocal, copyParams);
    }
    outputQueueY.FreeTensor(outputLocal);
}

template <typename T>
__aicore__ inline void Silu<T>::Process()
{
    if (blockLength_ <= 0) {
        return;
    }
    for (int64_t processed = 0; processed < blockLength_;) {
        const int64_t remaining = blockLength_ - processed;
        const int64_t currentNum = ubLength_ < remaining ? ubLength_ : remaining;
        const auto progress = processed / ubLength_;
        CopyIn(progress, currentNum);
        Compute(currentNum);
        CopyOut(progress, currentNum);
        processed += currentNum;
    }
}

} // namespace NsSilu
#endif // SILU_H
