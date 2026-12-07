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
    __aicore__ inline void ProcessLastAxis();
    __aicore__ inline void ProcessInnerAxis();
    __aicore__ inline void ProcessRow(int64_t row);
    __aicore__ inline void ProcessColumnBlock(int64_t outerIdx, int64_t colIdx);
    __aicore__ inline void CopyIn(const LocalTensor<T>& dst, int64_t gmOffset, int64_t count);
    __aicore__ inline void CopyOut(const LocalTensor<T>& src, int64_t gmOffset, int64_t count);
    __aicore__ inline void CastToFloat(const LocalTensor<float>& dst, const LocalTensor<T>& src, int64_t count);
    __aicore__ inline void CastFromFloat(const LocalTensor<T>& dst, const LocalTensor<float>& src, int64_t count);
    __aicore__ inline float ReduceMaxValue(int64_t count);
    __aicore__ inline float ReduceSumValue(int64_t count);

private:
    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueueX;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outputQueueY;
    TBuf<TPosition::VECCALC> fp32Buf;
    TBuf<TPosition::VECCALC> workBuf;
    TBuf<TPosition::VECCALC> auxBuf;

    GlobalTensor<T> inputGMX;
    GlobalTensor<T> outputGMY;

    LocalTensor<float> fp32T;
    LocalTensor<float> workT;
    LocalTensor<float> auxT;

    int64_t outer_ = 0;
    int64_t axis_ = 0;
    int64_t inner_ = 0;
    int64_t tile_ = 0;
    int64_t colBlocks_ = 1;
    int64_t unitStart_ = 0;
    int64_t unitEnd_ = 0;
};

template <typename T>
__aicore__ inline void Softmax<T>::Init(GM_ADDR x, GM_ADDR y, const SoftmaxTilingData* tilingData)
{
    inputGMX.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x));
    outputGMY.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(y));

    outer_ = tilingData->outer;
    axis_ = tilingData->axis;
    inner_ = tilingData->inner;
    tile_ = tilingData->ubFactor;
    colBlocks_ = tilingData->colBlocks > 0 ? tilingData->colBlocks : 1;

    const int64_t totalUnits = (inner_ == 1) ? outer_ : outer_ * colBlocks_;
    const int64_t blockFactor = tilingData->blockFactor > 0 ? tilingData->blockFactor : 1;
    const int64_t blockIdx = static_cast<int64_t>(GetBlockIdx());
    unitStart_ = blockIdx * blockFactor;
    unitEnd_ = unitStart_ + blockFactor;
    if (unitEnd_ > totalUnits) {
        unitEnd_ = totalUnits;
    }

    const uint32_t tileBytes = static_cast<uint32_t>(tile_) * static_cast<uint32_t>(sizeof(T));
    const uint32_t fp32Bytes = static_cast<uint32_t>(tile_) * static_cast<uint32_t>(sizeof(float));
    const uint32_t auxBytes = fp32Bytes > 32U * sizeof(float) ? fp32Bytes : 32U * sizeof(float);
    pipe.InitBuffer(inputQueueX, BUFFER_NUM, tileBytes);
    pipe.InitBuffer(outputQueueY, BUFFER_NUM, tileBytes);
    pipe.InitBuffer(fp32Buf, fp32Bytes);
    pipe.InitBuffer(workBuf, fp32Bytes);
    pipe.InitBuffer(auxBuf, auxBytes);

    fp32T = fp32Buf.Get<float>();
    workT = workBuf.Get<float>();
    auxT = auxBuf.Get<float>();
}

template <typename T>
__aicore__ inline void Softmax<T>::CopyIn(const LocalTensor<T>& dst, int64_t gmOffset, int64_t count)
{
    DataCopyExtParams params;
    params.blockCount = 1;
    params.blockLen = static_cast<uint32_t>(count * static_cast<int64_t>(sizeof(T)));
    params.srcStride = 0;
    params.dstStride = 0;
    params.rsv = 0;
    DataCopyPadExtParams<T> padParams;
    DataCopyPad(dst, inputGMX[gmOffset], params, padParams);
}

template <typename T>
__aicore__ inline void Softmax<T>::CopyOut(const LocalTensor<T>& src, int64_t gmOffset, int64_t count)
{
    DataCopyExtParams params;
    params.blockCount = 1;
    params.blockLen = static_cast<uint32_t>(count * static_cast<int64_t>(sizeof(T)));
    params.srcStride = 0;
    params.dstStride = 0;
    params.rsv = 0;
    DataCopyPad(outputGMY[gmOffset], src, params);
}

template <typename T>
__aicore__ inline void Softmax<T>::CastToFloat(const LocalTensor<float>& dst, const LocalTensor<T>& src, int64_t count)
{
    if constexpr (sizeof(T) == sizeof(float)) {
        Adds(dst, src, 0.0f, static_cast<int32_t>(count));
    } else {
        Cast(dst, src, RoundMode::CAST_NONE, static_cast<uint32_t>(count));
    }
}

template <typename T>
__aicore__ inline void Softmax<T>::CastFromFloat(const LocalTensor<T>& dst, const LocalTensor<float>& src, int64_t count)
{
    if constexpr (sizeof(T) == sizeof(float)) {
        Adds(dst, src, 0.0f, static_cast<int32_t>(count));
    } else {
        Cast(dst, src, RoundMode::CAST_RINT, static_cast<uint32_t>(count));
    }
}

template <typename T>
__aicore__ inline float Softmax<T>::ReduceMaxValue(int64_t count)
{
    ReduceMax(auxT, fp32T, workT, static_cast<int32_t>(count), false);
    SetFlag<HardEvent::V_S>(EVENT_ID0);
    WaitFlag<HardEvent::V_S>(EVENT_ID0);
    return auxT.GetValue(0);
}

template <typename T>
__aicore__ inline float Softmax<T>::ReduceSumValue(int64_t count)
{
    ReduceSum(auxT, fp32T, workT, static_cast<int32_t>(count));
    SetFlag<HardEvent::V_S>(EVENT_ID0);
    WaitFlag<HardEvent::V_S>(EVENT_ID0);
    return auxT.GetValue(0);
}

// inner == 1：沿最后一维做 softmax，每个任务处理一行
template <typename T>
__aicore__ inline void Softmax<T>::ProcessRow(int64_t row)
{
    const int64_t rowOffset = row * axis_;

    // 第一遍：求最大值
    float rowMax = 0.0f;
    bool firstChunk = true;
    for (int64_t off = 0; off < axis_; off += tile_) {
        int64_t count = axis_ - off;
        if (count > tile_) {
            count = tile_;
        }
        LocalTensor<T> inT = inputQueueX.AllocTensor<T>();
        CopyIn(inT, rowOffset + off, count);
        inputQueueX.EnQue(inT);
        inT = inputQueueX.DeQue<T>();
        CastToFloat(fp32T, inT, count);
        inputQueueX.FreeTensor(inT);

        const float chunkMax = ReduceMaxValue(count);
        if (firstChunk || chunkMax > rowMax) {
            rowMax = chunkMax;
            firstChunk = false;
        }
    }

    // 第二遍：求 exp 之和
    float rowSum = 0.0f;
    for (int64_t off = 0; off < axis_; off += tile_) {
        int64_t count = axis_ - off;
        if (count > tile_) {
            count = tile_;
        }
        LocalTensor<T> inT = inputQueueX.AllocTensor<T>();
        CopyIn(inT, rowOffset + off, count);
        inputQueueX.EnQue(inT);
        inT = inputQueueX.DeQue<T>();
        CastToFloat(fp32T, inT, count);
        inputQueueX.FreeTensor(inT);

        Adds(fp32T, fp32T, -rowMax, static_cast<int32_t>(count)); // 等价于 Subs：x + (-m) == x - m
        Exp(fp32T, fp32T, static_cast<int32_t>(count));
        rowSum += ReduceSumValue(count);
    }
    if (rowSum == 0.0f) {
        rowSum = 1.0f;
    }
    const float invSum = 1.0f / rowSum;

    // 第三遍：归一化并写出
    for (int64_t off = 0; off < axis_; off += tile_) {
        int64_t count = axis_ - off;
        if (count > tile_) {
            count = tile_;
        }
        LocalTensor<T> inT = inputQueueX.AllocTensor<T>();
        CopyIn(inT, rowOffset + off, count);
        inputQueueX.EnQue(inT);
        inT = inputQueueX.DeQue<T>();
        CastToFloat(fp32T, inT, count);
        inputQueueX.FreeTensor(inT);

        Adds(fp32T, fp32T, -rowMax, static_cast<int32_t>(count)); // 等价于 Subs：x + (-m) == x - m
        Exp(fp32T, fp32T, static_cast<int32_t>(count));
        Muls(fp32T, fp32T, invSum, static_cast<int32_t>(count));

        LocalTensor<T> outT = outputQueueY.AllocTensor<T>();
        CastFromFloat(outT, fp32T, count);
        outputQueueY.EnQue(outT);
        outT = outputQueueY.DeQue<T>();
        CopyOut(outT, rowOffset + off, count);
        outputQueueY.FreeTensor(outT);
    }
}

template <typename T>
__aicore__ inline void Softmax<T>::ProcessLastAxis()
{
    for (int64_t row = unitStart_; row < unitEnd_; ++row) {
        ProcessRow(row);
    }
}

// inner > 1：归一化轴不是最后一维，按列块处理 [axis, cols] 的二维切片
template <typename T>
__aicore__ inline void Softmax<T>::ProcessColumnBlock(int64_t outerIdx, int64_t colIdx)
{
    const int64_t colOff = colIdx * tile_;
    int64_t cols = inner_ - colOff;
    if (cols > tile_) {
        cols = tile_;
    }
    const int64_t base = outerIdx * axis_ * inner_ + colOff;
    const int32_t cnt = static_cast<int32_t>(cols);

    // 第一遍：逐行求列最大值
    for (int64_t r = 0; r < axis_; ++r) {
        LocalTensor<T> inT = inputQueueX.AllocTensor<T>();
        CopyIn(inT, base + r * inner_, cols);
        inputQueueX.EnQue(inT);
        inT = inputQueueX.DeQue<T>();
        CastToFloat(fp32T, inT, cols);
        inputQueueX.FreeTensor(inT);

        if (r == 0) {
            Adds(workT, fp32T, 0.0f, cnt);
        } else {
            Max(workT, workT, fp32T, cnt);
        }
    }

    // 第二遍：逐行累加 exp
    Duplicate(auxT, 0.0f, cnt);
    for (int64_t r = 0; r < axis_; ++r) {
        LocalTensor<T> inT = inputQueueX.AllocTensor<T>();
        CopyIn(inT, base + r * inner_, cols);
        inputQueueX.EnQue(inT);
        inT = inputQueueX.DeQue<T>();
        CastToFloat(fp32T, inT, cols);
        inputQueueX.FreeTensor(inT);

        Sub(fp32T, fp32T, workT, cnt);
        Exp(fp32T, fp32T, cnt);
        Add(auxT, auxT, fp32T, cnt);
    }

    // 第三遍：逐行归一化并写出
    for (int64_t r = 0; r < axis_; ++r) {
        LocalTensor<T> inT = inputQueueX.AllocTensor<T>();
        CopyIn(inT, base + r * inner_, cols);
        inputQueueX.EnQue(inT);
        inT = inputQueueX.DeQue<T>();
        CastToFloat(fp32T, inT, cols);
        inputQueueX.FreeTensor(inT);

        Sub(fp32T, fp32T, workT, cnt);
        Exp(fp32T, fp32T, cnt);
        Div(fp32T, fp32T, auxT, cnt);

        LocalTensor<T> outT = outputQueueY.AllocTensor<T>();
        CastFromFloat(outT, fp32T, cols);
        outputQueueY.EnQue(outT);
        outT = outputQueueY.DeQue<T>();
        CopyOut(outT, base + r * inner_, cols);
        outputQueueY.FreeTensor(outT);
    }
}

template <typename T>
__aicore__ inline void Softmax<T>::ProcessInnerAxis()
{
    int64_t unit = unitStart_;
    int64_t outerIdx = unitStart_ / colBlocks_;
    int64_t colIdx = unitStart_ % colBlocks_;
    while (unit < unitEnd_) {
        ProcessColumnBlock(outerIdx, colIdx);
        ++unit;
        ++colIdx;
        if (colIdx >= colBlocks_) {
            colIdx = 0;
            ++outerIdx;
        }
    }
}

template <typename T>
__aicore__ inline void Softmax<T>::Process()
{
    if (unitStart_ >= unitEnd_ || axis_ <= 0 || tile_ <= 0) {
        return;
    }
    if (inner_ == 1) {
        ProcessLastAxis();
    } else {
        ProcessInnerAxis();
    }
}

} // namespace NsSoftmax
#endif // SOFTMAX_H
