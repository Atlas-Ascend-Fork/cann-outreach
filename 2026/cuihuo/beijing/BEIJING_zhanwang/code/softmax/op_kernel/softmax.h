/*!
 * \file softmax.h
 * \brief Softmax 算子 kernel 类定义
 */

#ifndef SOFTMAX_H
#define SOFTMAX_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "softmax_tiling_data.h"
#include "softmax_tiling_key.h"

namespace NsSoftmax {

using namespace AscendC;

constexpr int32_t BUFFER_NUM = 2;

template <typename T>
class Softmax {
public:
    __aicore__ inline Softmax(){};

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, const SoftmaxTilingData* tilingData);
    __aicore__ inline void Process();

private:
    __aicore__ inline void CopyIn(int64_t progress, int64_t currentNum);
    __aicore__ inline void CopyOut(int64_t progress, int64_t currentNum);
    __aicore__ inline void Compute(int64_t currentNum);
    __aicore__ inline float TileMax(int64_t progress, int64_t currentNum);
    __aicore__ inline float TileExpSum(int64_t progress, int64_t currentNum, float maxVal);
    __aicore__ inline void CastToFloat(const LocalTensor<float>& dst, const LocalTensor<T>& src, int64_t num);
    __aicore__ inline void CastFromFloat(const LocalTensor<T>& dst, const LocalTensor<float>& src, int64_t num);

private:
    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueueX;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outputQueueY;

    TBuf<TPosition::VECCALC> castBuf_;
    TBuf<TPosition::VECCALC> reduceBuf_;
    TBuf<TPosition::VECCALC> scalarBuf_;

    GlobalTensor<T> inputGMX;
    GlobalTensor<T> outputGMY;

    int64_t blockLength_ = 0;
    int64_t ubLength_ = 0;
    int64_t rowLen_ = 0;
    int64_t rowsPerCore_ = 0;
    int64_t rowNum_ = 0;
    float maxVal_ = 0.0f;
    float invSum_ = 0.0f;
};

template <typename T>
__aicore__ inline void Softmax<T>::Init(GM_ADDR x, GM_ADDR y, const SoftmaxTilingData* tilingData)
{
    inputGMX.SetGlobalBuffer((__gm__ T*)x, tilingData->totalNum);
    outputGMY.SetGlobalBuffer((__gm__ T*)y, tilingData->totalNum);

    blockLength_ = tilingData->blockFactor;
    ubLength_ = tilingData->ubFactor;
    rowLen_ = tilingData->rowLen;
    rowsPerCore_ = tilingData->rowsPerCore;
    rowNum_ = tilingData->rowNum;

    if (ubLength_ <= 0) {
        ubLength_ = 1;
    }
    if (rowLen_ <= 0) {
        rowLen_ = ubLength_;
    }
    if (rowsPerCore_ <= 0) {
        rowsPerCore_ = 1;
    }

    pipe.InitBuffer(inputQueueX, BUFFER_NUM, ubLength_ * sizeof(T));
    pipe.InitBuffer(outputQueueY, BUFFER_NUM, ubLength_ * sizeof(T));
    pipe.InitBuffer(castBuf_, ubLength_ * sizeof(float));
    pipe.InitBuffer(reduceBuf_, ubLength_ * sizeof(float));
    pipe.InitBuffer(scalarBuf_, 32 * sizeof(float));
}

template <typename T>
__aicore__ inline void Softmax<T>::CopyIn(int64_t progress, int64_t currentNum)
{
    LocalTensor<T> xLocal = inputQueueX.AllocTensor<T>();
    DataCopy(xLocal, inputGMX[progress], static_cast<int32_t>(currentNum));
    inputQueueX.EnQue(xLocal);
}

template <typename T>
__aicore__ inline void Softmax<T>::CopyOut(int64_t progress, int64_t currentNum)
{
    LocalTensor<T> yLocal = outputQueueY.DeQue<T>();
    DataCopy(outputGMY[progress], yLocal, static_cast<int32_t>(currentNum));
    outputQueueY.FreeTensor(yLocal);
}

template <typename T>
__aicore__ inline void Softmax<T>::CastToFloat(const LocalTensor<float>& dst, const LocalTensor<T>& src, int64_t num)
{
    if constexpr (sizeof(T) == sizeof(float)) {
        Adds(dst, src, 0.0f, static_cast<int32_t>(num));
    } else {
        Cast(dst, src, RoundMode::CAST_NONE, static_cast<int32_t>(num));
    }
}

template <typename T>
__aicore__ inline void Softmax<T>::CastFromFloat(const LocalTensor<T>& dst, const LocalTensor<float>& src, int64_t num)
{
    if constexpr (sizeof(T) == sizeof(float)) {
        Adds(dst, src, 0.0f, static_cast<int32_t>(num));
    } else {
        Cast(dst, src, RoundMode::CAST_RINT, static_cast<int32_t>(num));
    }
}

template <typename T>
__aicore__ inline float Softmax<T>::TileMax(int64_t progress, int64_t currentNum)
{
    CopyIn(progress, currentNum);
    LocalTensor<T> xLocal = inputQueueX.DeQue<T>();
    LocalTensor<float> castLocal = castBuf_.Get<float>();
    CastToFloat(castLocal, xLocal, currentNum);

    LocalTensor<float> reduceLocal = reduceBuf_.Get<float>();
    LocalTensor<float> scalarLocal = scalarBuf_.Get<float>();
    ReduceMax<float>(scalarLocal, castLocal, reduceLocal, static_cast<int32_t>(currentNum));
    float value = scalarLocal.GetValue(0);

    inputQueueX.FreeTensor(xLocal);
    return value;
}

template <typename T>
__aicore__ inline float Softmax<T>::TileExpSum(int64_t progress, int64_t currentNum, float maxVal)
{
    CopyIn(progress, currentNum);
    LocalTensor<T> xLocal = inputQueueX.DeQue<T>();
    LocalTensor<float> castLocal = castBuf_.Get<float>();
    CastToFloat(castLocal, xLocal, currentNum);

    Adds(castLocal, castLocal, -maxVal, static_cast<int32_t>(currentNum));
    Exp(castLocal, castLocal, static_cast<int32_t>(currentNum));

    LocalTensor<float> reduceLocal = reduceBuf_.Get<float>();
    LocalTensor<float> scalarLocal = scalarBuf_.Get<float>();
    ReduceSum<float>(scalarLocal, castLocal, reduceLocal, static_cast<int32_t>(currentNum));
    float value = scalarLocal.GetValue(0);

    inputQueueX.FreeTensor(xLocal);
    return value;
}

template <typename T>
__aicore__ inline void Softmax<T>::Compute(int64_t currentNum)
{
    LocalTensor<T> xLocal = inputQueueX.DeQue<T>();
    LocalTensor<float> castLocal = castBuf_.Get<float>();
    CastToFloat(castLocal, xLocal, currentNum);

    Adds(castLocal, castLocal, -maxVal_, static_cast<int32_t>(currentNum));
    Exp(castLocal, castLocal, static_cast<int32_t>(currentNum));
    Muls(castLocal, castLocal, invSum_, static_cast<int32_t>(currentNum));

    LocalTensor<T> yLocal = outputQueueY.AllocTensor<T>();
    CastFromFloat(yLocal, castLocal, currentNum);
    outputQueueY.EnQue(yLocal);

    inputQueueX.FreeTensor(xLocal);
}

template <typename T>
__aicore__ inline void Softmax<T>::Process()
{
    int64_t rowStart = AscendC::GetBlockIdx() * rowsPerCore_;
    if (rowStart >= rowNum_) {
        return;
    }
    int64_t rowEnd = rowStart + rowsPerCore_;
    if (rowEnd > rowNum_) {
        rowEnd = rowNum_;
    }

    for (int64_t row = rowStart; row < rowEnd; ++row) {
        int64_t baseOffset = row * rowLen_;

        float rowMax = -3.402823466e+38f;
        for (int64_t offset = 0; offset < rowLen_; offset += ubLength_) {
            int64_t num = rowLen_ - offset;
            if (num > ubLength_) {
                num = ubLength_;
            }
            float tileMax = TileMax(baseOffset + offset, num);
            if (tileMax > rowMax) {
                rowMax = tileMax;
            }
        }

        float rowSum = 0.0f;
        for (int64_t offset = 0; offset < rowLen_; offset += ubLength_) {
            int64_t num = rowLen_ - offset;
            if (num > ubLength_) {
                num = ubLength_;
            }
            rowSum += TileExpSum(baseOffset + offset, num, rowMax);
        }
        float invSum = (rowSum != 0.0f) ? (1.0f / rowSum) : 0.0f;

        for (int64_t offset = 0; offset < rowLen_; offset += ubLength_) {
            int64_t num = rowLen_ - offset;
            if (num > ubLength_) {
                num = ubLength_;
            }
            int64_t progress = baseOffset + offset;
            CopyIn(progress, num);
            maxVal_ = rowMax;
            invSum_ = invSum;
            Compute(num);
            CopyOut(progress, num);
        }
    }
}

} // namespace NsSoftmax
#endif // SOFTMAX_H
