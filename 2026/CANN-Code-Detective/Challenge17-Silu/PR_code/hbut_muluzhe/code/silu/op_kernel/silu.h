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
    TBuf<TPosition::VECCALC> tmpBuf0;
    TBuf<TPosition::VECCALC> tmpBuf1;

    GlobalTensor<T> inputGMX;
    GlobalTensor<T> outputGMY;

    int64_t blockLength_ = 0;
    int64_t ubLength_ = 0;
};

template <typename T>
__aicore__ inline void Silu<T>::Init(GM_ADDR x, GM_ADDR y, const SiluTilingData* tilingData)
{
    const int64_t blockIdx = static_cast<int64_t>(GetBlockIdx());
    const int64_t blockFactor = tilingData->blockFactor;
    const int64_t offset = blockIdx * blockFactor;

    // 当前核负责的数据长度：除最后一个核外均为 blockFactor
    blockLength_ = tilingData->totalNum - offset;
    if (blockLength_ > blockFactor) {
        blockLength_ = blockFactor;
    }
    if (blockLength_ < 0) {
        blockLength_ = 0;
    }

    ubLength_ = tilingData->ubFactor;
    if (ubLength_ <= 0) {
        ubLength_ = 1;
    }

    inputGMX.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x) + offset, blockLength_);
    outputGMY.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(y) + offset, blockLength_);

    pipe.InitBuffer(inputQueueX, BUFFER_NUM, static_cast<uint32_t>(ubLength_ * sizeof(T)));
    pipe.InitBuffer(outputQueueY, BUFFER_NUM, static_cast<uint32_t>(ubLength_ * sizeof(T)));
    pipe.InitBuffer(tmpBuf0, static_cast<uint32_t>(ubLength_ * sizeof(float)));
    if constexpr (sizeof(T) == 2) {
        pipe.InitBuffer(tmpBuf1, static_cast<uint32_t>(ubLength_ * sizeof(float)));
    }
}

template <typename T>
__aicore__ inline void Silu<T>::CopyIn(int64_t progress, int64_t currentNum)
{
    LocalTensor<T> xLocal = inputQueueX.AllocTensor<T>();
    const DataCopyExtParams copyParams(1, static_cast<uint32_t>(currentNum * sizeof(T)), 0, 0, 0);
    const DataCopyPadExtParams<T> padParams;
    DataCopyPad(xLocal, inputGMX[progress * ubLength_], copyParams, padParams);
    inputQueueX.EnQue(xLocal);
}

template <typename T>
__aicore__ inline void Silu<T>::Compute(int64_t currentNum)
{
    LocalTensor<T> xLocal = inputQueueX.DeQue<T>();
    LocalTensor<T> yLocal = outputQueueY.AllocTensor<T>();
    LocalTensor<float> tmp0 = tmpBuf0.Get<float>();
    const int32_t count = static_cast<int32_t>(currentNum);

    // y = x * sigmoid(x) = x / (1 + exp(-x))
    if constexpr (sizeof(T) == 4) {
        Muls(tmp0, xLocal, -1.0f, count);
        Exp(tmp0, tmp0, count);
        Adds(tmp0, tmp0, 1.0f, count);
        Div(yLocal, xLocal, tmp0, count);
    } else {
        // 半精度输入统一转成 float 计算，避免精度损失
        LocalTensor<float> tmp1 = tmpBuf1.Get<float>();
        Cast(tmp0, xLocal, RoundMode::CAST_NONE, count);
        Muls(tmp1, tmp0, -1.0f, count);
        Exp(tmp1, tmp1, count);
        Adds(tmp1, tmp1, 1.0f, count);
        Div(tmp1, tmp0, tmp1, count);
        Cast(yLocal, tmp1, RoundMode::CAST_RINT, count);
    }

    inputQueueX.FreeTensor(xLocal);
    outputQueueY.EnQue(yLocal);
}

template <typename T>
__aicore__ inline void Silu<T>::CopyOut(int64_t progress, int64_t currentNum)
{
    LocalTensor<T> yLocal = outputQueueY.DeQue<T>();
    const DataCopyExtParams copyParams(1, static_cast<uint32_t>(currentNum * sizeof(T)), 0, 0, 0);
    DataCopyPad(outputGMY[progress * ubLength_], yLocal, copyParams);
    outputQueueY.FreeTensor(yLocal);
}

template <typename T>
__aicore__ inline void Silu<T>::Process()
{
    if (blockLength_ <= 0) {
        return;
    }
    const int64_t loopCount = (blockLength_ + ubLength_ - 1) / ubLength_;
    for (int64_t i = 0; i < loopCount; ++i) {
        int64_t currentNum = blockLength_ - i * ubLength_;
        if (currentNum > ubLength_) {
            currentNum = ubLength_;
        }
        CopyIn(i, currentNum);
        Compute(currentNum);
        CopyOut(i, currentNum);
    }
}

} // namespace NsSilu
#endif // SILU_H
