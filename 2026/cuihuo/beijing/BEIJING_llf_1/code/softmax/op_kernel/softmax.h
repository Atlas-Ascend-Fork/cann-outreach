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
constexpr float NEG_INF = -3.402823466e+38F;

template <typename T>
class Softmax {
public:
    __aicore__ inline Softmax(){};

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, const SoftmaxTilingData* tilingData);
    __aicore__ inline void Process();

private:
    __aicore__ inline void ProcessRows();
    __aicore__ inline void ProcessColumns();
    __aicore__ inline void SoftmaxColumnChunk(int64_t slabBase, int64_t colStart, int64_t count);
    __aicore__ inline void CopyIn(int64_t base, int64_t count);
    __aicore__ inline void CopyOut(int64_t base, int64_t count);
    __aicore__ inline void Compute(int64_t count);
    __aicore__ inline void ComputeMax(int64_t count, float& maxVal);
    __aicore__ inline void ComputeExpSum(int64_t count, float maxVal, float& sumVal);
    __aicore__ inline void ComputeExpOut(int64_t count, float maxVal, float invSum);
    __aicore__ inline void CastIn(const LocalTensor<float>& dst, const LocalTensor<T>& src, int64_t count);
    __aicore__ inline void CastOut(const LocalTensor<T>& dst, const LocalTensor<float>& src, int64_t count);

private:
    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueueX;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outputQueueY;
    TBuf<TPosition::VECCALC> floatBuf;
    TBuf<TPosition::VECCALC> workBuf;
    TBuf<TPosition::VECCALC> sumBuf;
    TBuf<TPosition::VECCALC> scalarBuf;

    GlobalTensor<T> inputGMX;
    GlobalTensor<T> outputGMY;

    int64_t rowNum_ = 0;   // 独立 softmax 列数（outer * inner）
    int64_t axisLen_ = 0;  // softmax 轴长度
    int64_t inner_ = 1;    // softmax 轴之后的连续元素数
    int64_t ubFactor_ = 0; // 单次 UB 处理的最大元素数
    int64_t rowStart_ = 0;
    int64_t rowEnd_ = 0;
};

template <typename T>
__aicore__ inline void Softmax<T>::Init(GM_ADDR x, GM_ADDR y, const SoftmaxTilingData* tilingData)
{
    inputGMX.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x));
    outputGMY.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(y));

    rowNum_ = tilingData->rowNum;
    axisLen_ = tilingData->axisLen;
    inner_ = tilingData->inner;
    ubFactor_ = tilingData->ubFactor;

    const int64_t blockFactor = tilingData->blockFactor;
    rowStart_ = static_cast<int64_t>(GetBlockIdx()) * blockFactor;
    rowEnd_ = rowStart_ + blockFactor;
    if (rowEnd_ > rowNum_) {
        rowEnd_ = rowNum_;
    }
    if (rowStart_ > rowNum_) {
        rowStart_ = rowNum_;
    }

    pipe.InitBuffer(inputQueueX, BUFFER_NUM, static_cast<uint32_t>(ubFactor_ * sizeof(T)));
    pipe.InitBuffer(outputQueueY, BUFFER_NUM, static_cast<uint32_t>(ubFactor_ * sizeof(T)));
    pipe.InitBuffer(floatBuf, static_cast<uint32_t>(ubFactor_ * sizeof(float)));
    pipe.InitBuffer(workBuf, static_cast<uint32_t>(ubFactor_ * sizeof(float)));
    pipe.InitBuffer(sumBuf, static_cast<uint32_t>(ubFactor_ * sizeof(float)));
    pipe.InitBuffer(scalarBuf, 32);
}

template <typename T>
__aicore__ inline void Softmax<T>::CastIn(
    const LocalTensor<float>& dst, const LocalTensor<T>& src, int64_t count)
{
    const int32_t num = static_cast<int32_t>(count);
    if constexpr (sizeof(T) == sizeof(float)) {
        Adds(dst, src, 0.0f, num);
    } else {
        Cast(dst, src, RoundMode::CAST_NONE, num);
    }
}

template <typename T>
__aicore__ inline void Softmax<T>::CastOut(
    const LocalTensor<T>& dst, const LocalTensor<float>& src, int64_t count)
{
    const int32_t num = static_cast<int32_t>(count);
    if constexpr (sizeof(T) == sizeof(float)) {
        Adds(dst, src, 0.0f, num);
    } else {
        Cast(dst, src, RoundMode::CAST_RINT, num);
    }
}

template <typename T>
__aicore__ inline void Softmax<T>::CopyIn(int64_t base, int64_t count)
{
    LocalTensor<T> xin = inputQueueX.AllocTensor<T>();
    DataCopyExtParams params;
    params.blockCount = 1;
    params.blockLen = static_cast<uint32_t>(count * sizeof(T));
    params.srcStride = 0;
    params.dstStride = 0;
    DataCopyPadExtParams<T> padParams;
    DataCopyPad(xin, inputGMX[base], params, padParams);
    inputQueueX.EnQue(xin);
}

template <typename T>
__aicore__ inline void Softmax<T>::CopyOut(int64_t base, int64_t count)
{
    LocalTensor<T> yout = outputQueueY.DeQue<T>();
    DataCopyExtParams params;
    params.blockCount = 1;
    params.blockLen = static_cast<uint32_t>(count * sizeof(T));
    params.srcStride = 0;
    params.dstStride = 0;
    DataCopyPad(outputGMY[base], yout, params);
    outputQueueY.FreeTensor(yout);
}

template <typename T>
__aicore__ inline void Softmax<T>::Compute(int64_t count)
{
    LocalTensor<T> xin = inputQueueX.DeQue<T>();
    LocalTensor<T> yout = outputQueueY.AllocTensor<T>();
    LocalTensor<float> fbuf = floatBuf.Get<float>();
    LocalTensor<float> work = workBuf.Get<float>();
    LocalTensor<float> scal = scalarBuf.Get<float>();
    const int32_t num = static_cast<int32_t>(count);

    CastIn(fbuf, xin, count);
    PipeBarrier<PIPE_V>();
    ReduceMax(scal, fbuf, work, num);
    const float maxVal = scal.GetValue(0);
    Adds(fbuf, fbuf, -maxVal, num);
    PipeBarrier<PIPE_V>();
    Exp(fbuf, fbuf, num);
    PipeBarrier<PIPE_V>();
    ReduceSum(scal, fbuf, work, num);
    const float sumVal = scal.GetValue(0);
    Muls(fbuf, fbuf, 1.0f / sumVal, num);
    PipeBarrier<PIPE_V>();
    CastOut(yout, fbuf, count);
    PipeBarrier<PIPE_V>();

    inputQueueX.FreeTensor(xin);
    outputQueueY.EnQue(yout);
}

template <typename T>
__aicore__ inline void Softmax<T>::ComputeMax(int64_t count, float& maxVal)
{
    LocalTensor<T> xin = inputQueueX.DeQue<T>();
    LocalTensor<float> fbuf = floatBuf.Get<float>();
    LocalTensor<float> work = workBuf.Get<float>();
    LocalTensor<float> scal = scalarBuf.Get<float>();

    CastIn(fbuf, xin, count);
    PipeBarrier<PIPE_V>();
    ReduceMax(scal, fbuf, work, static_cast<int32_t>(count));
    const float value = scal.GetValue(0);
    if (value > maxVal) {
        maxVal = value;
    }
    inputQueueX.FreeTensor(xin);
}

template <typename T>
__aicore__ inline void Softmax<T>::ComputeExpSum(int64_t count, float maxVal, float& sumVal)
{
    LocalTensor<T> xin = inputQueueX.DeQue<T>();
    LocalTensor<float> fbuf = floatBuf.Get<float>();
    LocalTensor<float> work = workBuf.Get<float>();
    LocalTensor<float> scal = scalarBuf.Get<float>();
    const int32_t num = static_cast<int32_t>(count);

    CastIn(fbuf, xin, count);
    PipeBarrier<PIPE_V>();
    Adds(fbuf, fbuf, -maxVal, num);
    PipeBarrier<PIPE_V>();
    Exp(fbuf, fbuf, num);
    PipeBarrier<PIPE_V>();
    ReduceSum(scal, fbuf, work, num);
    sumVal += scal.GetValue(0);
    inputQueueX.FreeTensor(xin);
}

template <typename T>
__aicore__ inline void Softmax<T>::ComputeExpOut(int64_t count, float maxVal, float invSum)
{
    LocalTensor<T> xin = inputQueueX.DeQue<T>();
    LocalTensor<T> yout = outputQueueY.AllocTensor<T>();
    LocalTensor<float> fbuf = floatBuf.Get<float>();
    const int32_t num = static_cast<int32_t>(count);

    CastIn(fbuf, xin, count);
    PipeBarrier<PIPE_V>();
    Adds(fbuf, fbuf, -maxVal, num);
    PipeBarrier<PIPE_V>();
    Exp(fbuf, fbuf, num);
    PipeBarrier<PIPE_V>();
    Muls(fbuf, fbuf, invSum, num);
    PipeBarrier<PIPE_V>();
    CastOut(yout, fbuf, count);
    PipeBarrier<PIPE_V>();

    inputQueueX.FreeTensor(xin);
    outputQueueY.EnQue(yout);
}

// inner == 1：每个 softmax 切片在 GM 上连续，按行整体（或分块三遍）处理
template <typename T>
__aicore__ inline void Softmax<T>::ProcessRows()
{
    for (int64_t row = rowStart_; row < rowEnd_; ++row) {
        const int64_t base = row * axisLen_;

        if (axisLen_ <= ubFactor_) {
            CopyIn(base, axisLen_);
            Compute(axisLen_);
            CopyOut(base, axisLen_);
            continue;
        }

        // 长行：分块三遍处理（求最大值、求指数和、归一化输出）
        float maxVal = NEG_INF;
        for (int64_t offset = 0; offset < axisLen_; offset += ubFactor_) {
            int64_t cnt = axisLen_ - offset;
            if (cnt > ubFactor_) {
                cnt = ubFactor_;
            }
            CopyIn(base + offset, cnt);
            ComputeMax(cnt, maxVal);
        }

        float sumVal = 0.0f;
        for (int64_t offset = 0; offset < axisLen_; offset += ubFactor_) {
            int64_t cnt = axisLen_ - offset;
            if (cnt > ubFactor_) {
                cnt = ubFactor_;
            }
            CopyIn(base + offset, cnt);
            ComputeExpSum(cnt, maxVal, sumVal);
        }

        const float invSum = 1.0f / sumVal;
        for (int64_t offset = 0; offset < axisLen_; offset += ubFactor_) {
            int64_t cnt = axisLen_ - offset;
            if (cnt > ubFactor_) {
                cnt = ubFactor_;
            }
            CopyIn(base + offset, cnt);
            ComputeExpOut(cnt, maxVal, invSum);
            CopyOut(base + offset, cnt);
        }
    }
}

// inner > 1：不同列之间 softmax 相互独立；把列方向连续的一段作为向量，
// 沿 softmax 轴逐行累加，避免任何跨步访存
template <typename T>
__aicore__ inline void Softmax<T>::ProcessColumns()
{
    int64_t row = rowStart_;
    while (row < rowEnd_) {
        const int64_t outer = row / inner_;
        const int64_t colStart = row - outer * inner_;
        int64_t colEnd = rowEnd_ - outer * inner_;
        if (colEnd > inner_) {
            colEnd = inner_;
        }
        const int64_t slabBase = outer * axisLen_ * inner_;

        for (int64_t col = colStart; col < colEnd; col += ubFactor_) {
            int64_t cnt = colEnd - col;
            if (cnt > ubFactor_) {
                cnt = ubFactor_;
            }
            SoftmaxColumnChunk(slabBase, col, cnt);
        }
        row = outer * inner_ + colEnd;
    }
}

template <typename T>
__aicore__ inline void Softmax<T>::SoftmaxColumnChunk(int64_t slabBase, int64_t colStart, int64_t count)
{
    LocalTensor<float> maxVec = floatBuf.Get<float>();
    LocalTensor<float> sumVec = sumBuf.Get<float>();
    LocalTensor<float> work = workBuf.Get<float>();
    const int32_t num = static_cast<int32_t>(count);

    // 第一遍：逐行求列最大值
    Duplicate(maxVec, NEG_INF, num);
    PipeBarrier<PIPE_V>();
    for (int64_t i = 0; i < axisLen_; ++i) {
        const int64_t base = slabBase + i * inner_ + colStart;
        CopyIn(base, count);
        LocalTensor<T> xin = inputQueueX.DeQue<T>();
        CastIn(work, xin, count);
        PipeBarrier<PIPE_V>();
        Max(maxVec, maxVec, work, num);
        inputQueueX.FreeTensor(xin);
    }

    // 第二遍：逐行求 exp(x - max) 的列和
    Duplicate(sumVec, 0.0f, num);
    PipeBarrier<PIPE_V>();
    for (int64_t i = 0; i < axisLen_; ++i) {
        const int64_t base = slabBase + i * inner_ + colStart;
        CopyIn(base, count);
        LocalTensor<T> xin = inputQueueX.DeQue<T>();
        CastIn(work, xin, count);
        PipeBarrier<PIPE_V>();
        Sub(work, work, maxVec, num);
        PipeBarrier<PIPE_V>();
        Exp(work, work, num);
        PipeBarrier<PIPE_V>();
        Add(sumVec, sumVec, work, num);
        inputQueueX.FreeTensor(xin);
    }

    // 第三遍：逐行归一化并写回
    for (int64_t i = 0; i < axisLen_; ++i) {
        const int64_t base = slabBase + i * inner_ + colStart;
        CopyIn(base, count);
        LocalTensor<T> xin = inputQueueX.DeQue<T>();
        LocalTensor<T> yout = outputQueueY.AllocTensor<T>();
        CastIn(work, xin, count);
        PipeBarrier<PIPE_V>();
        Sub(work, work, maxVec, num);
        PipeBarrier<PIPE_V>();
        Exp(work, work, num);
        PipeBarrier<PIPE_V>();
        Div(work, work, sumVec, num);
        PipeBarrier<PIPE_V>();
        CastOut(yout, work, count);
        PipeBarrier<PIPE_V>();
        inputQueueX.FreeTensor(xin);
        outputQueueY.EnQue(yout);
        CopyOut(base, count);
    }
}

template <typename T>
__aicore__ inline void Softmax<T>::Process()
{
    if (inner_ == 1) {
        ProcessRows();
    } else {
        ProcessColumns();
    }
}

} // namespace NsSoftmax
#endif // SOFTMAX_H
