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

constexpr int32_t BUFFER_NUM = 1;
constexpr int64_t LANE_GROUP = 64;  // 非最后一维时每个 lane 分组的向量长度
constexpr int64_t SCALAR_PAD = 8;   // 标量累加器补齐长度
constexpr float FLOAT_NEG_MAX = -3.402823466e+38f;

__aicore__ inline int64_t MinInt64(int64_t a, int64_t b)
{
    return a < b ? a : b;
}

__aicore__ inline uint32_t AlignUpBytes(int64_t bytes)
{
    if (bytes <= 0) {
        return 32U;
    }
    return static_cast<uint32_t>(((bytes + 31) / 32) * 32);
}

__aicore__ inline void SyncVtoS()
{
    const int32_t eventId = static_cast<int32_t>(GetTPipePtr()->FetchEventID(HardEvent::V_S));
    SetFlag<HardEvent::V_S>(eventId);
    WaitFlag<HardEvent::V_S>(eventId);
}

template <typename T>
class Softmax {
public:
    __aicore__ inline Softmax(){};

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, const SoftmaxTilingData* tilingData);
    __aicore__ inline void Process();

private:
    __aicore__ inline void CopyIn(int64_t offset, int64_t num);
    __aicore__ inline void CopyOut(const LocalTensor<T>& src, int64_t offset, int64_t num);
    __aicore__ inline void CopyInRows(int64_t offset, int64_t rows);
    __aicore__ inline void CopyOutRows(const LocalTensor<T>& src, int64_t offset, int64_t rows);
    __aicore__ inline void ToFloat(const LocalTensor<float>& dst, const LocalTensor<T>& src, int64_t num);
    __aicore__ inline void FromFloat(const LocalTensor<T>& dst, const LocalTensor<float>& src, int64_t num);
    __aicore__ inline void LoadToFloat(int64_t offset, int64_t num);
    __aicore__ inline void StoreFromFloat(int64_t offset, int64_t num);
    __aicore__ inline void ProcessLastDim();
    __aicore__ inline void RowInUb(int64_t rowOffset);
    __aicore__ inline void RowChunked(int64_t rowOffset);
    __aicore__ inline void ProcessInnerDim();
    __aicore__ inline void FullGroup(int64_t base);
    __aicore__ inline void ProcessSmallInner();

private:
    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueueX;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outputQueueY;
    TBuf<TPosition::VECCALC> floatBuf;
    TBuf<TPosition::VECCALC> reduceBuf;
    TBuf<TPosition::VECCALC> maxBuf;
    TBuf<TPosition::VECCALC> sumBuf;
    TBuf<TPosition::VECCALC> tmpBuf;

    GlobalTensor<T> inputGMX;
    GlobalTensor<T> outputGMY;

    int64_t blockLength_ = 0;
    int64_t ubLength_ = 0;

    int64_t totalNum_ = 0;
    int64_t outer_ = 1;
    int64_t dim_ = 1;
    int64_t inner_ = 1;
    int64_t blockFactor_ = 1;
    int64_t ubFactor_ = 1;
};

template <typename T>
__aicore__ inline void Softmax<T>::Init(GM_ADDR x, GM_ADDR y, const SoftmaxTilingData* tilingData)
{
    totalNum_ = tilingData->totalNum;
    blockFactor_ = tilingData->blockFactor;
    ubFactor_ = tilingData->ubFactor;
    outer_ = tilingData->outerSize;
    dim_ = tilingData->dimSize;
    inner_ = tilingData->innerSize;

    blockLength_ = blockFactor_;
    ubLength_ = ubFactor_;

    inputGMX.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x));
    outputGMY.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(y));

    // 每个 UB 迭代实际处理的元素个数
    const int64_t chunkElems = (inner_ >= LANE_GROUP) ? (ubFactor_ * LANE_GROUP) : ubFactor_;
    const uint32_t tBufBytes = AlignUpBytes(chunkElems * static_cast<int64_t>(sizeof(T)) + 32);
    const uint32_t fBufBytes = AlignUpBytes(chunkElems * static_cast<int64_t>(sizeof(float)) + 32);
    const int64_t workElems = chunkElems / 16 + 64;
    const uint32_t wBufBytes = AlignUpBytes(workElems * static_cast<int64_t>(sizeof(float)));

    pipe.InitBuffer(inputQueueX, BUFFER_NUM, tBufBytes);
    pipe.InitBuffer(outputQueueY, BUFFER_NUM, tBufBytes);
    pipe.InitBuffer(floatBuf, fBufBytes);
    pipe.InitBuffer(reduceBuf, wBufBytes);
    pipe.InitBuffer(maxBuf, 256U);
    pipe.InitBuffer(sumBuf, 256U);
    pipe.InitBuffer(tmpBuf, 256U);
}

template <typename T>
__aicore__ inline void Softmax<T>::CopyIn(int64_t offset, int64_t num)
{
    LocalTensor<T> xT = inputQueueX.AllocTensor<T>();
    DataCopyExtParams params;
    params.blockCount = 1;
    params.blockLen = static_cast<uint32_t>(num * static_cast<int64_t>(sizeof(T)));
    params.srcStride = 0;
    params.dstStride = 0;
    params.rsv = 0;
    DataCopyPadExtParams<T> padParams;
    DataCopyPad(xT, inputGMX[offset], params, padParams);
    inputQueueX.EnQue(xT);
}

template <typename T>
__aicore__ inline void Softmax<T>::CopyOut(const LocalTensor<T>& src, int64_t offset, int64_t num)
{
    DataCopyExtParams params;
    params.blockCount = 1;
    params.blockLen = static_cast<uint32_t>(num * static_cast<int64_t>(sizeof(T)));
    params.srcStride = 0;
    params.dstStride = 0;
    params.rsv = 0;
    DataCopyPad(outputGMY[offset], src, params);
}

template <typename T>
__aicore__ inline void Softmax<T>::CopyInRows(int64_t offset, int64_t rows)
{
    LocalTensor<T> xT = inputQueueX.AllocTensor<T>();
    DataCopyExtParams params;
    params.blockCount = static_cast<uint16_t>(rows);
    params.blockLen = static_cast<uint32_t>(LANE_GROUP * static_cast<int64_t>(sizeof(T)));
    params.srcStride = static_cast<uint32_t>((inner_ - LANE_GROUP) * static_cast<int64_t>(sizeof(T)));
    params.dstStride = 0;
    params.rsv = 0;
    DataCopyPadExtParams<T> padParams;
    DataCopyPad(xT, inputGMX[offset], params, padParams);
    inputQueueX.EnQue(xT);
}

template <typename T>
__aicore__ inline void Softmax<T>::CopyOutRows(const LocalTensor<T>& src, int64_t offset, int64_t rows)
{
    DataCopyExtParams params;
    params.blockCount = static_cast<uint16_t>(rows);
    params.blockLen = static_cast<uint32_t>(LANE_GROUP * static_cast<int64_t>(sizeof(T)));
    params.srcStride = 0;
    params.dstStride = static_cast<uint32_t>((inner_ - LANE_GROUP) * static_cast<int64_t>(sizeof(T)));
    params.rsv = 0;
    DataCopyPad(outputGMY[offset], src, params);
}

template <typename T>
__aicore__ inline void Softmax<T>::ToFloat(const LocalTensor<float>& dst, const LocalTensor<T>& src, int64_t num)
{
    if constexpr (IsSameType<T, float>::value) {
        Adds(dst, src, 0.0f, static_cast<int32_t>(num));
    } else {
        Cast(dst, src, RoundMode::CAST_NONE, static_cast<uint32_t>(num));
    }
}

template <typename T>
__aicore__ inline void Softmax<T>::FromFloat(const LocalTensor<T>& dst, const LocalTensor<float>& src, int64_t num)
{
    if constexpr (IsSameType<T, float>::value) {
        Adds(dst, src, 0.0f, static_cast<int32_t>(num));
    } else if constexpr (IsSameType<T, bfloat16_t>::value) {
        Cast(dst, src, RoundMode::CAST_RINT, static_cast<uint32_t>(num));
    } else {
        Cast(dst, src, RoundMode::CAST_NONE, static_cast<uint32_t>(num));
    }
}

template <typename T>
__aicore__ inline void Softmax<T>::LoadToFloat(int64_t offset, int64_t num)
{
    CopyIn(offset, num);
    LocalTensor<T> xT = inputQueueX.DeQue<T>();
    LocalTensor<float> xF = floatBuf.Get<float>();
    ToFloat(xF, xT, num);
    inputQueueX.FreeTensor(xT);
}

template <typename T>
__aicore__ inline void Softmax<T>::StoreFromFloat(int64_t offset, int64_t num)
{
    LocalTensor<T> yT = outputQueueY.AllocTensor<T>();
    LocalTensor<float> xF = floatBuf.Get<float>();
    FromFloat(yT, xF, num);
    outputQueueY.EnQue(yT);
    yT = outputQueueY.DeQue<T>();
    CopyOut(yT, offset, num);
    outputQueueY.FreeTensor(yT);
}

template <typename T>
__aicore__ inline void Softmax<T>::Process()
{
    if (totalNum_ <= 0 || outer_ <= 0 || dim_ <= 0 || inner_ <= 0) {
        return;
    }
    if (inner_ == 1) {
        ProcessLastDim();
    } else if (inner_ >= LANE_GROUP) {
        ProcessInnerDim();
    } else {
        ProcessSmallInner();
    }
}

// ------------------------- 最后一维（inner == 1） -------------------------
template <typename T>
__aicore__ inline void Softmax<T>::ProcessLastDim()
{
    const int64_t start = static_cast<int64_t>(GetBlockIdx()) * blockFactor_;
    const int64_t end = MinInt64(start + blockFactor_, outer_);
    if (start >= end) {
        return;
    }
    if (dim_ <= ubFactor_) {
        for (int64_t r = start; r < end; ++r) {
            RowInUb(r * dim_);
        }
    } else {
        for (int64_t r = start; r < end; ++r) {
            RowChunked(r * dim_);
        }
    }
}

template <typename T>
__aicore__ inline void Softmax<T>::RowInUb(int64_t rowOffset)
{
    const int32_t n = static_cast<int32_t>(dim_);
    LocalTensor<float> xF = floatBuf.Get<float>();
    LocalTensor<float> workF = reduceBuf.Get<float>();
    LocalTensor<float> maxF = maxBuf.Get<float>();
    LocalTensor<float> sumF = sumBuf.Get<float>();

    LoadToFloat(rowOffset, dim_);
    ReduceMax(maxF, xF, workF, n, false);
    SyncVtoS();
    const float maxVal = maxF.GetValue(0);
    Adds(xF, xF, -maxVal, n);
    Exp(xF, xF, n);
    ReduceSum(sumF, xF, workF, n);
    SyncVtoS();
    const float sumVal = sumF.GetValue(0);
    Muls(xF, xF, 1.0f / sumVal, n);
    StoreFromFloat(rowOffset, dim_);
}

template <typename T>
__aicore__ inline void Softmax<T>::RowChunked(int64_t rowOffset)
{
    const int64_t D = dim_;
    const int64_t chunk = ubFactor_;
    LocalTensor<float> xF = floatBuf.Get<float>();
    LocalTensor<float> workF = reduceBuf.Get<float>();
    LocalTensor<float> maxAcc = maxBuf.Get<float>();
    LocalTensor<float> sumAcc = sumBuf.Get<float>();
    LocalTensor<float> tmp = tmpBuf.Get<float>();

    // 第一遍：求最大值
    Duplicate(maxAcc, FLOAT_NEG_MAX, static_cast<int32_t>(SCALAR_PAD));
    for (int64_t c = 0; c < D; c += chunk) {
        const int64_t n = MinInt64(chunk, D - c);
        LoadToFloat(rowOffset + c, n);
        ReduceMax(tmp, xF, workF, static_cast<int32_t>(n), false);
        Max(maxAcc, maxAcc, tmp, static_cast<int32_t>(SCALAR_PAD));
    }
    SyncVtoS();
    const float maxVal = maxAcc.GetValue(0);

    // 第二遍：求 exp(x - max) 的和
    Duplicate(sumAcc, 0.0f, static_cast<int32_t>(SCALAR_PAD));
    for (int64_t c = 0; c < D; c += chunk) {
        const int64_t n = MinInt64(chunk, D - c);
        LoadToFloat(rowOffset + c, n);
        Adds(xF, xF, -maxVal, static_cast<int32_t>(n));
        Exp(xF, xF, static_cast<int32_t>(n));
        ReduceSum(tmp, xF, workF, static_cast<int32_t>(n));
        Add(sumAcc, sumAcc, tmp, static_cast<int32_t>(SCALAR_PAD));
    }
    SyncVtoS();
    const float sumVal = sumAcc.GetValue(0);
    const float recip = 1.0f / sumVal;

    // 第三遍：归一化并写回
    for (int64_t c = 0; c < D; c += chunk) {
        const int64_t n = MinInt64(chunk, D - c);
        LoadToFloat(rowOffset + c, n);
        Adds(xF, xF, -maxVal, static_cast<int32_t>(n));
        Exp(xF, xF, static_cast<int32_t>(n));
        Muls(xF, xF, recip, static_cast<int32_t>(n));
        StoreFromFloat(rowOffset + c, n);
    }
}

// ------------------------- 非最后一维（inner > 1） -------------------------
template <typename T>
__aicore__ inline void Softmax<T>::ProcessInnerDim()
{
    const int64_t groupsPerOuter = (inner_ + LANE_GROUP - 1) / LANE_GROUP;
    const int64_t totalGroups = outer_ * groupsPerOuter;
    const int64_t start = static_cast<int64_t>(GetBlockIdx()) * blockFactor_;
    const int64_t end = MinInt64(start + blockFactor_, totalGroups);
    for (int64_t g = start; g < end; ++g) {
        const int64_t o = g / groupsPerOuter;
        const int64_t gl = g - o * groupsPerOuter;
        int64_t i0 = gl * LANE_GROUP;
        if (i0 + LANE_GROUP > inner_) {
            // 最后一组前移，保证整组都是 LANE_GROUP 个 lane（重复计算不影响结果）
            i0 = inner_ - LANE_GROUP;
        }
        FullGroup(o * dim_ * inner_ + i0);
    }
}

template <typename T>
__aicore__ inline void Softmax<T>::FullGroup(int64_t base)
{
    const int64_t D = dim_;
    const int64_t rowsChunk = ubFactor_;
    const int64_t groupElems = LANE_GROUP;
    const int32_t g = static_cast<int32_t>(LANE_GROUP);
    LocalTensor<float> xF = floatBuf.Get<float>();
    LocalTensor<float> maxAcc = maxBuf.Get<float>();
    LocalTensor<float> sumAcc = sumBuf.Get<float>();

    // 第一遍：逐行求 lane 方向的最大值
    Duplicate(maxAcc, FLOAT_NEG_MAX, g);
    for (int64_t r0 = 0; r0 < D; r0 += rowsChunk) {
        const int64_t rows = MinInt64(rowsChunk, D - r0);
        CopyInRows(base + r0 * inner_, rows);
        LocalTensor<T> xT = inputQueueX.DeQue<T>();
        ToFloat(xF, xT, rows * groupElems);
        inputQueueX.FreeTensor(xT);
        for (int64_t r = 0; r < rows; ++r) {
            Max(maxAcc, maxAcc, xF[static_cast<uint32_t>(r * groupElems)], g);
        }
    }

    // 第二遍：求 exp(x - max) 的 sum
    Duplicate(sumAcc, 0.0f, g);
    for (int64_t r0 = 0; r0 < D; r0 += rowsChunk) {
        const int64_t rows = MinInt64(rowsChunk, D - r0);
        CopyInRows(base + r0 * inner_, rows);
        LocalTensor<T> xT = inputQueueX.DeQue<T>();
        ToFloat(xF, xT, rows * groupElems);
        inputQueueX.FreeTensor(xT);
        for (int64_t r = 0; r < rows; ++r) {
            LocalTensor<float> row = xF[static_cast<uint32_t>(r * groupElems)];
            Sub(row, row, maxAcc, g);
            Exp(row, row, g);
            Add(sumAcc, sumAcc, row, g);
        }
    }

    // 第三遍：归一化并写回
    for (int64_t r0 = 0; r0 < D; r0 += rowsChunk) {
        const int64_t rows = MinInt64(rowsChunk, D - r0);
        CopyInRows(base + r0 * inner_, rows);
        LocalTensor<T> xT = inputQueueX.DeQue<T>();
        ToFloat(xF, xT, rows * groupElems);
        inputQueueX.FreeTensor(xT);
        for (int64_t r = 0; r < rows; ++r) {
            LocalTensor<float> row = xF[static_cast<uint32_t>(r * groupElems)];
            Sub(row, row, maxAcc, g);
            Exp(row, row, g);
            Div(row, row, sumAcc, g);
        }
        LocalTensor<T> yT = outputQueueY.AllocTensor<T>();
        FromFloat(yT, xF, rows * groupElems);
        outputQueueY.EnQue(yT);
        yT = outputQueueY.DeQue<T>();
        CopyOutRows(yT, base + r0 * inner_, rows);
        outputQueueY.FreeTensor(yT);
    }
}

template <typename T>
__aicore__ inline void Softmax<T>::ProcessSmallInner()
{
    const int64_t start = static_cast<int64_t>(GetBlockIdx()) * blockFactor_;
    const int64_t end = MinInt64(start + blockFactor_, outer_);
    const int32_t n = static_cast<int32_t>(inner_);
    LocalTensor<float> xF = floatBuf.Get<float>();
    LocalTensor<float> maxAcc = maxBuf.Get<float>();
    LocalTensor<float> sumAcc = sumBuf.Get<float>();

    for (int64_t o = start; o < end; ++o) {
        const int64_t base = o * dim_ * inner_;
        // 第一遍：求最大值
        Duplicate(maxAcc, FLOAT_NEG_MAX, n);
        for (int64_t d = 0; d < dim_; ++d) {
            LoadToFloat(base + d * inner_, inner_);
            Max(maxAcc, maxAcc, xF, n);
        }
        // 第二遍：求和
        Duplicate(sumAcc, 0.0f, n);
        for (int64_t d = 0; d < dim_; ++d) {
            LoadToFloat(base + d * inner_, inner_);
            Sub(xF, xF, maxAcc, n);
            Exp(xF, xF, n);
            Add(sumAcc, sumAcc, xF, n);
        }
        // 第三遍：归一化并写回
        for (int64_t d = 0; d < dim_; ++d) {
            LoadToFloat(base + d * inner_, inner_);
            Sub(xF, xF, maxAcc, n);
            Exp(xF, xF, n);
            Div(xF, xF, sumAcc, n);
            StoreFromFloat(base + d * inner_, inner_);
        }
    }
}

} // namespace NsSoftmax
#endif // SOFTMAX_H
