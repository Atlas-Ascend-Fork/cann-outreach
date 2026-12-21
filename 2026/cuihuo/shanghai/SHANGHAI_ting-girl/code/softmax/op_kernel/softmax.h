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

template <typename A, typename B>
struct SoftmaxIsSame {
    static constexpr bool value = false;
};
template <typename A>
struct SoftmaxIsSame<A, A> {
    static constexpr bool value = true;
};

constexpr int32_t BUFFER_NUM = 2;

template <typename T>
class Softmax {
public:
    __aicore__ inline Softmax(){};

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, const SoftmaxTilingData* tilingData);
    __aicore__ inline void Process();

private:
    __aicore__ inline void ProcessContiguous();
    __aicore__ inline void ProcessStrided();

    __aicore__ inline LocalTensor<T> LoadToFloat(const GlobalTensor<T>& src, LocalTensor<float>& fB, int64_t count);
    __aicore__ inline void StoreFromFloat(const GlobalTensor<T>& dst, const LocalTensor<float>& fB, LocalTensor<T>& tB,
                                          int64_t count);

private:
    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueueX;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outputQueueY;
    TBuf<QuePosition::VECCALC> bufF;
    TBuf<QuePosition::VECCALC> bufV1;
    TBuf<QuePosition::VECCALC> bufV2;
    TBuf<QuePosition::VECCALC> bufS;

    GlobalTensor<T> inputGMX;
    GlobalTensor<T> outputGMY;

    int64_t totalNum_ = 0;
    int64_t ubLen_ = 1;
    int64_t inner_ = 1;
    int64_t outer_ = 1;
    int64_t stride_ = 1;
};

template <typename T>
__aicore__ inline void Softmax<T>::Init(GM_ADDR x, GM_ADDR y, const SoftmaxTilingData* tilingData)
{
    totalNum_ = tilingData->blockFactor;
    ubLen_ = tilingData->ubFactor;
    inner_ = tilingData->inner;
    outer_ = tilingData->outer;
    stride_ = tilingData->stride;
    if (inner_ <= 0) {
        inner_ = 1;
    }
    if (outer_ <= 0) {
        outer_ = 1;
    }
    if (stride_ <= 0) {
        stride_ = 1;
    }
    if (ubLen_ <= 0) {
        ubLen_ = 1;
    }

    inputGMX.SetGlobalBuffer((__gm__ T*)x, totalNum_);
    outputGMY.SetGlobalBuffer((__gm__ T*)y, totalNum_);

    pipe.InitBuffer(inputQueueX, BUFFER_NUM, ubLen_ * sizeof(T));
    pipe.InitBuffer(outputQueueY, BUFFER_NUM, ubLen_ * sizeof(T));
    pipe.InitBuffer(bufF, ubLen_ * sizeof(float));
    pipe.InitBuffer(bufV1, ubLen_ * sizeof(float));
    pipe.InitBuffer(bufV2, ubLen_ * sizeof(float));
    pipe.InitBuffer(bufS, 64);
}

template <typename T>
__aicore__ inline LocalTensor<T> Softmax<T>::LoadToFloat(const GlobalTensor<T>& src, LocalTensor<float>& fB,
                                                         int64_t count)
{
    LocalTensor<T> tB = inputQueueX.AllocTensor<T>();
    DataCopyPad(tB, src, DataCopyExtParams(1, static_cast<uint32_t>(count * sizeof(T)), 0, 0, 0),
                DataCopyPadExtParams<T>(false, 0, 0, static_cast<T>(0)));
    inputQueueX.EnQue(tB);
    tB = inputQueueX.DeQue<T>();
    if constexpr (SoftmaxIsSame<T, float>::value) {
        fB = tB;
    } else {
        fB = bufF.Get<float>();
        Cast(fB, tB, RoundMode::CAST_NONE, static_cast<int32_t>(count));
    }
    return tB;
}

template <typename T>
__aicore__ inline void Softmax<T>::StoreFromFloat(const GlobalTensor<T>& dst, const LocalTensor<float>& fB,
                                                  LocalTensor<T>& tB, int64_t count)
{
    LocalTensor<T> yB = outputQueueY.AllocTensor<T>();
    if constexpr (SoftmaxIsSame<T, float>::value) {
        Adds(yB, fB, 0.0f, static_cast<int32_t>(count));
    } else {
        Cast(yB, fB, RoundMode::CAST_RINT, static_cast<int32_t>(count));
    }
    outputQueueY.EnQue(yB);
    yB = outputQueueY.DeQue<T>();
    DataCopyPad(dst, yB, DataCopyExtParams(1, static_cast<uint32_t>(count * sizeof(T)), 0, 0, 0));
    outputQueueY.FreeTensor(yB);
    inputQueueX.FreeTensor(tB);
}

template <typename T>
__aicore__ inline void Softmax<T>::ProcessContiguous()
{
    const int64_t groupNum = outer_;
    for (int64_t g = 0; g < groupNum; ++g) {
        const int64_t groupBase = g * inner_;

        float maxVF = 0.0f;
        bool maxInited = false;
        float sumV = 0.0f;

        int64_t remain = inner_;
        while (remain > 0) {
            const int64_t curNum = (remain < ubLen_) ? remain : ubLen_;
            const int64_t off = groupBase + inner_ - remain;
            LocalTensor<float> fB;
            LocalTensor<T> tB = LoadToFloat(inputGMX[off], fB, curNum);
            LocalTensor<float> work = bufV1.Get<float>();
            LocalTensor<float> mx = bufS.Get<float>();
            ReduceMax(mx, fB, work, static_cast<int32_t>(curNum));
            const float lmv = mx.GetValue(0);
            if (!maxInited || lmv > maxVF) {
                maxVF = lmv;
                maxInited = true;
            }
            inputQueueX.FreeTensor(tB);
            remain -= curNum;
        }

        const float negMax = -maxVF;

        remain = inner_;
        while (remain > 0) {
            const int64_t curNum = (remain < ubLen_) ? remain : ubLen_;
            const int64_t off = groupBase + inner_ - remain;
            LocalTensor<float> fB;
            LocalTensor<T> tB = LoadToFloat(inputGMX[off], fB, curNum);
            LocalTensor<float> work = bufV1.Get<float>();
            LocalTensor<float> mx = bufS.Get<float>();
            Adds(fB, fB, negMax, static_cast<int32_t>(curNum));
            Exp(fB, fB, static_cast<int32_t>(curNum));
            ReduceSum(mx, fB, work, static_cast<int32_t>(curNum));
            sumV += mx.GetValue(0);
            inputQueueX.FreeTensor(tB);
            remain -= curNum;
        }

        const float invSum = (sumV == 0.0f) ? 0.0f : (1.0f / sumV);

        remain = inner_;
        while (remain > 0) {
            const int64_t curNum = (remain < ubLen_) ? remain : ubLen_;
            const int64_t off = groupBase + inner_ - remain;
            LocalTensor<float> fB;
            LocalTensor<T> tB = LoadToFloat(inputGMX[off], fB, curNum);
            Adds(fB, fB, negMax, static_cast<int32_t>(curNum));
            Exp(fB, fB, static_cast<int32_t>(curNum));
            Muls(fB, fB, invSum, static_cast<int32_t>(curNum));
            StoreFromFloat(outputGMY[off], fB, tB, curNum);
            remain -= curNum;
        }
    }
}

template <typename T>
__aicore__ inline void Softmax<T>::ProcessStrided()
{
    const int64_t sChunk = ubLen_;
    for (int64_t o = 0; o < outer_; ++o) {
        const int64_t rowBase = o * inner_ * stride_;
        for (int64_t s0 = 0; s0 < stride_; s0 += sChunk) {
            const int64_t sc = ((s0 + sChunk) < stride_) ? sChunk : (stride_ - s0);
            if (sc <= 0) {
                break;
            }
            const int32_t sc32 = static_cast<int32_t>(sc);
            LocalTensor<float> maxVec = bufV1.Get<float>();
            LocalTensor<float> sumVec = bufV2.Get<float>();
            Duplicate(maxVec, -3.402823466e38f, sc32);
            Duplicate(sumVec, 0.0f, sc32);

            for (int64_t t = 0; t < inner_; ++t) {
                const int64_t off = rowBase + t * stride_ + s0;
                LocalTensor<float> fB;
                LocalTensor<T> tB = LoadToFloat(inputGMX[off], fB, sc);
                Max(maxVec, maxVec, fB, sc32);
                inputQueueX.FreeTensor(tB);
            }

            for (int64_t t = 0; t < inner_; ++t) {
                const int64_t off = rowBase + t * stride_ + s0;
                LocalTensor<float> fB;
                LocalTensor<T> tB = LoadToFloat(inputGMX[off], fB, sc);
                Sub(fB, fB, maxVec, sc32);
                Exp(fB, fB, sc32);
                Add(sumVec, sumVec, fB, sc32);
                inputQueueX.FreeTensor(tB);
            }

            for (int64_t t = 0; t < inner_; ++t) {
                const int64_t off = rowBase + t * stride_ + s0;
                LocalTensor<float> fB;
                LocalTensor<T> tB = LoadToFloat(inputGMX[off], fB, sc);
                Sub(fB, fB, maxVec, sc32);
                Exp(fB, fB, sc32);
                Div(fB, fB, sumVec, sc32);
                StoreFromFloat(outputGMY[off], fB, tB, sc);
            }
        }
    }
}

template <typename T>
__aicore__ inline void Softmax<T>::Process()
{
    if (stride_ == 1) {
        ProcessContiguous();
    } else {
        ProcessStrided();
    }
}

} // namespace NsSoftmax
#endif // SOFTMAX_H