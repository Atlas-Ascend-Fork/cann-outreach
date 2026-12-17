/*!
 * \file silu.h
 * \brief Silu 算子 kernel 类定义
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
    TBuf<TPosition::VECCALC> expBufA;
    TBuf<TPosition::VECCALC> expBufB;

    GlobalTensor<T> inputGMX;
    GlobalTensor<T> outputGMY;

    int64_t totalNum_ = 0;
    int64_t blockLength_ = 0;
    int64_t ubLength_ = 0;
};

// TODO: 实现具体的 kernel 逻辑
template <typename T>
__aicore__ inline void Silu<T>::Init(GM_ADDR x, GM_ADDR y, const SiluTilingData* tilingData)
{
    // TODO: 实现 Init 逻辑
    totalNum_ = tilingData->totalNum;
    blockLength_ = tilingData->blockFactor;
    ubLength_ = tilingData->ubFactor;

    inputGMX.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x), totalNum_);
    outputGMY.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(y), totalNum_);

    pipe.InitBuffer(inputQueueX, BUFFER_NUM, static_cast<uint32_t>(ubLength_ * sizeof(T)));
    pipe.InitBuffer(outputQueueY, BUFFER_NUM, static_cast<uint32_t>(ubLength_ * sizeof(T)));
    pipe.InitBuffer(expBufA, static_cast<uint32_t>(ubLength_ * sizeof(float)));
    pipe.InitBuffer(expBufB, static_cast<uint32_t>(ubLength_ * sizeof(float)));
}

template <typename T>
__aicore__ inline void Silu<T>::CopyIn(int64_t progress, int64_t currentNum)
{
    // TODO: 实现 CopyIn 逻辑
    LocalTensor<T> xLocal = inputQueueX.AllocTensor<T>();
    DataCopy(xLocal, inputGMX[progress], static_cast<uint32_t>(currentNum));
    inputQueueX.EnQue(xLocal);
}

template <typename T>
__aicore__ inline void Silu<T>::Compute(int64_t currentNum)
{
    // TODO: 实现 Compute 逻辑
    LocalTensor<T> xLocal = inputQueueX.DeQue<T>();
    LocalTensor<T> yLocal = outputQueueY.AllocTensor<T>();
    LocalTensor<float> expLocal = expBufB.Get<float>();
    int32_t calCount = static_cast<int32_t>(currentNum);

    if constexpr (sizeof(T) == sizeof(float)) {
        Muls(expLocal, xLocal, static_cast<float>(-1.0), calCount);
        Exp(expLocal, expLocal, calCount);
        Adds(expLocal, expLocal, static_cast<float>(1.0), calCount);
        Div(yLocal, xLocal, expLocal, calCount);
    } else {
        LocalTensor<float> xFp32 = expBufA.Get<float>();
        Cast(xFp32, xLocal, RoundMode::CAST_NONE, calCount);
        Muls(expLocal, xFp32, static_cast<float>(-1.0), calCount);
        Exp(expLocal, expLocal, calCount);
        Adds(expLocal, expLocal, static_cast<float>(1.0), calCount);
        Div(expLocal, xFp32, expLocal, calCount);
        Cast(yLocal, expLocal, RoundMode::CAST_RINT, calCount);
    }

    inputQueueX.FreeTensor(xLocal);
    outputQueueY.EnQue<T>(yLocal);
}

template <typename T>
__aicore__ inline void Silu<T>::CopyOut(int64_t progress, int64_t currentNum)
{
    // TODO: 实现 CopyOut 逻辑
    LocalTensor<T> yLocal = outputQueueY.DeQue<T>();
    DataCopy(outputGMY[progress], yLocal, static_cast<uint32_t>(currentNum));
    outputQueueY.FreeTensor(yLocal);
}

template <typename T>
__aicore__ inline void Silu<T>::Process()
{
    // TODO: 实现 Process 逻辑
    int64_t blockIdx = static_cast<int64_t>(GetBlockIdx());
    int64_t offset = blockIdx * blockLength_;
    if (offset >= totalNum_) {
        return;
    }

    int64_t blockLength = totalNum_ - offset;
    if (blockLength > blockLength_) {
        blockLength = blockLength_;
    }

    int64_t loopCount = (blockLength + ubLength_ - 1) / ubLength_;
    for (int64_t i = 0; i < loopCount; ++i) {
        int64_t currentNum = blockLength - i * ubLength_;
        if (currentNum > ubLength_) {
            currentNum = ubLength_;
        }
        CopyIn(offset + i * ubLength_, currentNum);
        Compute(currentNum);
        CopyOut(offset + i * ubLength_, currentNum);
    }
}

} // namespace NsSilu
#endif // SILU_H