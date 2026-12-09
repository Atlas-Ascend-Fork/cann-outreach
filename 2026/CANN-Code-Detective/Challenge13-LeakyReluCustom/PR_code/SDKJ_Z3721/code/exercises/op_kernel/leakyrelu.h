/*!
 * \file leakyrelu.h
 * \brief Leakyrelu 算子 kernel 类定义
 *
 * 语义：y = x > 0 ? x : negative_slope * x （与 numpy reference 一致）
 * 说明：
 *   - fp32 分支原生 float 计算；
 *   - fp16 分支先 Cast 到 float 计算（负半轴乘法在 fp32 域），
 *     再 CAST_RINT（round-to-nearest-even）舍回 half，与 numpy astype 一致；
 *   - 所有 dtype 分支都完整 InitBuffer。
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
constexpr int64_t UB_BLOCK_BYTES = 32;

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

    __aicore__ inline int64_t AlignBytes(int64_t bytes) const
    {
        return (bytes + UB_BLOCK_BYTES - 1) / UB_BLOCK_BYTES * UB_BLOCK_BYTES;
    }

private:
    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueueX;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outputQueueY;
    TBuf<TPosition::VECCALC> bufFloatTmp;
    TBuf<TPosition::VECCALC> bufFloatA;
    TBuf<TPosition::VECCALC> bufFloatB;
    TBuf<TPosition::VECCALC> bufMask;

    GlobalTensor<T> inputGMX;
    GlobalTensor<T> outputGMY;

    int64_t blockLength_ = 0;
    int64_t ubLength_ = 0;
    float negativeSlope_ = 0.01f;
};

template <typename T>
__aicore__ inline void Leakyrelu<T>::Init(GM_ADDR x, GM_ADDR y, const LeakyreluTilingData* tilingData)
{
    int64_t blockIdx = static_cast<int64_t>(GetBlockIdx());
    int64_t blockOffset = blockIdx * tilingData->blockFactor;
    int64_t remain = tilingData->totalNum - blockOffset;
    blockLength_ = remain > 0 ? remain : 0;
    if (blockLength_ > tilingData->blockFactor) {
        blockLength_ = tilingData->blockFactor;
    }
    ubLength_ = tilingData->ubFactor;
    if (ubLength_ <= 0) {
        ubLength_ = 1;
    }
    negativeSlope_ = tilingData->negativeSlope;

    inputGMX.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x) + blockOffset, blockLength_);
    outputGMY.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(y) + blockOffset, blockLength_);

    int64_t ubBytes = ubLength_ * static_cast<int64_t>(sizeof(T));
    pipe.InitBuffer(inputQueueX, BUFFER_NUM, ubBytes);
    pipe.InitBuffer(outputQueueY, BUFFER_NUM, ubBytes);
    pipe.InitBuffer(bufFloatTmp, ubLength_ * static_cast<int64_t>(sizeof(float)));
    pipe.InitBuffer(bufFloatA, ubLength_ * static_cast<int64_t>(sizeof(float)));
    pipe.InitBuffer(bufFloatB, ubLength_ * static_cast<int64_t>(sizeof(float)));
    pipe.InitBuffer(bufMask, AlignBytes(ubLength_));
}

template <typename T>
__aicore__ inline void Leakyrelu<T>::CopyIn(int64_t progress, int64_t currentNum)
{
    LocalTensor<T> xLocal = inputQueueX.template AllocTensor<T>();
    DataCopyExtParams copyParams{1, static_cast<uint32_t>(currentNum * static_cast<int64_t>(sizeof(T))), 0, 0, 0};
    DataCopyPadExtParams<T> padParams;
    DataCopyPad(xLocal, inputGMX[progress * ubLength_], copyParams, padParams);
    inputQueueX.EnQue(xLocal);
}

template <typename T>
__aicore__ inline void Leakyrelu<T>::Compute(int64_t currentNum)
{
    LocalTensor<T> xLocal = inputQueueX.template DeQue<T>();
    LocalTensor<T> yLocal = outputQueueY.template AllocTensor<T>();
    uint32_t count = static_cast<uint32_t>(currentNum);

    LocalTensor<float> tmp = bufFloatTmp.Get<float>();
    LocalTensor<uint8_t> mask = bufMask.Get<uint8_t>();

    if constexpr (sizeof(T) == sizeof(half)) {
        // fp16：转 fp32 计算负半轴乘法，最后 CAST_RINT 按 RNE 舍回 half
        LocalTensor<float> xf = bufFloatA.Get<float>();
        LocalTensor<float> yf = bufFloatB.Get<float>();
        Cast(xf, xLocal, RoundMode::CAST_NONE, count);
        Compares(mask, xf, 0.0f, CMPMODE::GT, count);
        Muls(tmp, xf, negativeSlope_, count);
        Select(yf, mask, xf, tmp, SELMODE::VSEL_TENSOR_TENSOR_MODE, count);
        Cast(yLocal, yf, RoundMode::CAST_RINT, count);
    } else {
        // fp32：原生 float 计算
        Compares(mask, xLocal, 0.0f, CMPMODE::GT, count);
        Muls(tmp, xLocal, negativeSlope_, count);
        Select(yLocal, mask, xLocal, tmp, SELMODE::VSEL_TENSOR_TENSOR_MODE, count);
    }

    outputQueueY.EnQue(yLocal);
    inputQueueX.FreeTensor(xLocal);
}

template <typename T>
__aicore__ inline void Leakyrelu<T>::CopyOut(int64_t progress, int64_t currentNum)
{
    LocalTensor<T> yLocal = outputQueueY.template DeQue<T>();
    DataCopyExtParams copyParams{1, static_cast<uint32_t>(currentNum * static_cast<int64_t>(sizeof(T))), 0, 0, 0};
    DataCopyPad(outputGMY[progress * ubLength_], yLocal, copyParams);
    outputQueueY.FreeTensor(yLocal);
}

template <typename T>
__aicore__ inline void Leakyrelu<T>::Process()
{
    int64_t loopCount = (blockLength_ + ubLength_ - 1) / ubLength_;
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

} // namespace NsLeakyrelu
#endif // LEAKYRELU_H
