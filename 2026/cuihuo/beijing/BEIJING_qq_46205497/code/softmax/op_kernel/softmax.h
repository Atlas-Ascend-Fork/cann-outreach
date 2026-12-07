/*!
 * \file softmax.h
 * \brief Softmax 算子 kernel 类定义
 *
 * 张量按 softmax 轴拆成 outerSize x axisSize x innerSize 三维：
 *   - innerSize == 1：沿最后一维归一化，逐行搬入 UB，用向量归约求 max/sum；
 *   - innerSize > 1 ：按 inner 方向切 tile，每个 tile 分三趟（max / sum / 归一化）
 *     遍历 axis，每次搬入 axisChunk x innerTile 的小块，按列做向量归约。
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
constexpr int64_t ALIGN_BYTES = 32;
// axis 较短时直接在 UB 上做标量归约，避免小长度 Reduce 接口的额外开销
constexpr int32_t SCALAR_REDUCE_MAX = 128;

__aicore__ inline int64_t AlignUpBytes(int64_t bytes)
{
    return (bytes + ALIGN_BYTES - 1) / ALIGN_BYTES * ALIGN_BYTES;
}

template <typename T>
class Softmax {
public:
    __aicore__ inline Softmax(){};

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, const SoftmaxTilingData* tilingData);
    __aicore__ inline void Process();

private:
    // innerSize == 1：逐行处理
    __aicore__ inline void CopyIn(int64_t lineIdx);
    __aicore__ inline void CopyOut(int64_t lineIdx);
    __aicore__ inline void Compute(int64_t lineIdx);
    __aicore__ inline int64_t GetLineBase(int64_t lineIdx) const
    {
        int64_t outer = lineIdx / innerSize_;
        int64_t inner = lineIdx - outer * innerSize_;
        return outer * axisSize_ * innerSize_ + inner;
    }

    // innerSize > 1：按 tile 处理
    __aicore__ inline void ProcessTile(int64_t outer, int64_t innerOffset, int64_t cols);
    __aicore__ inline void LoadRows(
        int64_t outerBase, int64_t innerOffset, int64_t rowStart, int64_t rows, int64_t cols);
    __aicore__ inline void StoreRows(
        int64_t outerBase, int64_t innerOffset, int64_t rowStart, int64_t rows, int64_t cols);
    __aicore__ inline void CastRowsToFloat(int64_t rows, int64_t cols, int64_t startRow);
    __aicore__ inline void CastRowsFromFloat(int64_t rows, int64_t cols, int64_t startRow);
    __aicore__ inline float ReduceRowMax(const LocalTensor<float>& src, int32_t count);
    __aicore__ inline float ReduceRowSum(const LocalTensor<float>& src, int32_t count);

private:
    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueueX;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outputQueueY;

    TBuf<TPosition::VECCALC> xfBuf;      // innerSize == 1 的计算缓存
    TBuf<TPosition::VECCALC> scratchBuf; // Reduce 接口的临时缓存
    TBuf<TPosition::VECCALC> dstBuf;     // Reduce 结果
    TBuf<TPosition::VECCALC> tileTBuf;   // innerSize > 1 的输入/输出 tile
    TBuf<TPosition::VECCALC> tileFBuf;   // innerSize > 1 的 float 计算 tile
    TBuf<TPosition::VECCALC> vecBuf;     // innerSize > 1 的列归约向量

    GlobalTensor<T> inputGMX;
    GlobalTensor<T> outputGMY;

    int64_t totalNum_ = 0;    // 总元素数量
    int64_t blockFactor_ = 1; // 每个核处理的工作项数
    int64_t outerSize_ = 1;   // softmax 轴之前的元素数乘积
    int64_t axisSize_ = 1;    // softmax 轴长度
    int64_t innerSize_ = 1;   // softmax 轴之后的元素数乘积
    int64_t lineCount_ = 0;   // innerSize == 1 时的行数 = outerSize_
    int64_t innerTile_ = 1;   // innerSize > 1 时每个 tile 的列数
    int64_t strideT_ = 1;     // T 类型 tile 每行的元素跨度（32B 对齐）
    int64_t strideF_ = 1;     // float tile 每行的元素跨度（32B 对齐）
    int64_t numInnerTiles_ = 1;
    int64_t tileCount_ = 0;
    int64_t axisChunk_ = 1;   // 一次 UB 循环处理的 axis 行数
};

template <typename T>
__aicore__ inline void Softmax<T>::Init(GM_ADDR x, GM_ADDR y, const SoftmaxTilingData* tilingData)
{
    totalNum_ = tilingData->totalNum;
    blockFactor_ = tilingData->blockFactor;
    outerSize_ = tilingData->outerSize;
    axisSize_ = tilingData->axisSize;
    innerSize_ = tilingData->innerSize;
    innerTile_ = tilingData->innerTile;
    lineCount_ = outerSize_ * innerSize_;
    if (blockFactor_ < 1) {
        blockFactor_ = 1;
    }
    if (innerTile_ < 1) {
        innerTile_ = 1;
    }

    inputGMX.SetGlobalBuffer((__gm__ T*)x, totalNum_);
    outputGMY.SetGlobalBuffer((__gm__ T*)y, totalNum_);

    if (innerSize_ == 1) {
        int64_t lineBytes = AlignUpBytes(axisSize_ * (int64_t)sizeof(T));
        int64_t floatBytes = AlignUpBytes(axisSize_ * (int64_t)sizeof(float));
        int64_t scratchBytes = AlignUpBytes((axisSize_ / 8 + 64) * (int64_t)sizeof(float));
        pipe.InitBuffer(inputQueueX, BUFFER_NUM, lineBytes);
        pipe.InitBuffer(outputQueueY, BUFFER_NUM, lineBytes);
        pipe.InitBuffer(xfBuf, floatBytes);
        pipe.InitBuffer(scratchBuf, scratchBytes);
        pipe.InitBuffer(dstBuf, ALIGN_BYTES * 4);
    } else {
        axisChunk_ = tilingData->ubFactor;
        if (axisChunk_ < 1) {
            axisChunk_ = 1;
        }
        if (axisChunk_ > axisSize_) {
            axisChunk_ = axisSize_;
        }
        strideT_ = AlignUpBytes(innerTile_ * (int64_t)sizeof(T)) / (int64_t)sizeof(T);
        strideF_ = AlignUpBytes(innerTile_ * (int64_t)sizeof(float)) / (int64_t)sizeof(float);
        numInnerTiles_ = (innerSize_ + innerTile_ - 1) / innerTile_;
        tileCount_ = outerSize_ * numInnerTiles_;
        pipe.InitBuffer(tileTBuf, axisChunk_ * strideT_ * (int64_t)sizeof(T));
        pipe.InitBuffer(tileFBuf, axisChunk_ * strideF_ * (int64_t)sizeof(float));
        pipe.InitBuffer(vecBuf, 2 * strideF_ * (int64_t)sizeof(float));
    }
}

template <typename T>
__aicore__ inline void Softmax<T>::CopyIn(int64_t lineIdx)
{
    LocalTensor<T> xLocal = inputQueueX.AllocTensor<T>();
    DataCopyExtParams copyParams(1, (uint32_t)(axisSize_ * (int64_t)sizeof(T)), 0, 0, 0);
    DataCopyPadExtParams<T> padParams;
    DataCopyPad(xLocal, inputGMX[GetLineBase(lineIdx)], copyParams, padParams);
    inputQueueX.EnQue(xLocal);
}

template <typename T>
__aicore__ inline void Softmax<T>::CopyOut(int64_t lineIdx)
{
    LocalTensor<T> yLocal = outputQueueY.DeQue<T>();
    DataCopyExtParams copyParams(1, (uint32_t)(axisSize_ * (int64_t)sizeof(T)), 0, 0, 0);
    DataCopyPad(outputGMY[GetLineBase(lineIdx)], yLocal, copyParams);
    outputQueueY.FreeTensor(yLocal);
}

template <typename T>
__aicore__ inline float Softmax<T>::ReduceRowMax(const LocalTensor<float>& src, int32_t count)
{
    if (count <= SCALAR_REDUCE_MAX) {
        float maxValue = src.GetValue(0);
        for (int32_t i = 1; i < count; ++i) {
            float value = src.GetValue(i);
            if (value > maxValue) {
                maxValue = value;
            }
        }
        return maxValue;
    }
    LocalTensor<float> scratch = scratchBuf.Get<float>();
    LocalTensor<float> dst = dstBuf.Get<float>();
    ReduceMax<float>(dst, src, scratch, count);
    PipeBarrier<PIPE_ALL>();
    return dst.GetValue(0);
}

template <typename T>
__aicore__ inline float Softmax<T>::ReduceRowSum(const LocalTensor<float>& src, int32_t count)
{
    if (count <= SCALAR_REDUCE_MAX) {
        float sumValue = 0.0f;
        for (int32_t i = 0; i < count; ++i) {
            sumValue += src.GetValue(i);
        }
        return sumValue;
    }
    LocalTensor<float> scratch = scratchBuf.Get<float>();
    LocalTensor<float> dst = dstBuf.Get<float>();
    ReduceSum<float>(dst, src, scratch, count);
    PipeBarrier<PIPE_ALL>();
    return dst.GetValue(0);
}

template <typename T>
__aicore__ inline void Softmax<T>::Compute(int64_t lineIdx)
{
    LocalTensor<T> xLocal = inputQueueX.DeQue<T>();
    LocalTensor<T> yLocal = outputQueueY.AllocTensor<T>();
    LocalTensor<float> xf = xfBuf.Get<float>();
    int32_t count = (int32_t)axisSize_;

    // 统一转到 float 计算，避免低精度中间结果误差
    if constexpr (sizeof(T) == sizeof(float)) {
        Adds(xf, xLocal, 0.0f, count);
    } else {
        Cast(xf, xLocal, RoundMode::CAST_NONE, count);
    }
    PipeBarrier<PIPE_ALL>();

    // 减最大值，保证数值稳定
    float maxValue = ReduceRowMax(xf, count);
    Adds(xf, xf, -maxValue, count);
    Exp(xf, xf, count);
    PipeBarrier<PIPE_ALL>();

    float sumValue = ReduceRowSum(xf, count);
    Muls(xf, xf, 1.0f / sumValue, count);

    if constexpr (sizeof(T) == sizeof(float)) {
        Adds(yLocal, xf, 0.0f, count);
    } else {
        Cast(yLocal, xf, RoundMode::CAST_RINT, count);
    }

    inputQueueX.FreeTensor(xLocal);
    outputQueueY.EnQue(yLocal);
}

template <typename T>
__aicore__ inline void Softmax<T>::CastRowsToFloat(int64_t rows, int64_t cols, int64_t startRow)
{
    LocalTensor<T> tileT = tileTBuf.Get<T>();
    LocalTensor<float> tileF = tileFBuf.Get<float>();
    for (int64_t k = 0; k < rows; ++k) {
        LocalTensor<T> src = tileT[(startRow + k) * strideT_];
        LocalTensor<float> dst = tileF[(startRow + k) * strideF_];
        if constexpr (sizeof(T) == sizeof(float)) {
            Adds(dst, src, 0.0f, (int32_t)cols);
        } else {
            Cast(dst, src, RoundMode::CAST_NONE, (int32_t)cols);
        }
    }
}

template <typename T>
__aicore__ inline void Softmax<T>::CastRowsFromFloat(int64_t rows, int64_t cols, int64_t startRow)
{
    LocalTensor<T> tileT = tileTBuf.Get<T>();
    LocalTensor<float> tileF = tileFBuf.Get<float>();
    for (int64_t k = 0; k < rows; ++k) {
        LocalTensor<float> src = tileF[(startRow + k) * strideF_];
        LocalTensor<T> dst = tileT[(startRow + k) * strideT_];
        if constexpr (sizeof(T) == sizeof(float)) {
            Adds(dst, src, 0.0f, (int32_t)cols);
        } else {
            Cast(dst, src, RoundMode::CAST_RINT, (int32_t)cols);
        }
    }
}

template <typename T>
__aicore__ inline void Softmax<T>::LoadRows(
    int64_t outerBase, int64_t innerOffset, int64_t rowStart, int64_t rows, int64_t cols)
{
    LocalTensor<T> tileT = tileTBuf.Get<T>();
    DataCopyExtParams copyParams(1, (uint32_t)(cols * (int64_t)sizeof(T)), 0, 0, 0);
    DataCopyPadExtParams<T> padParams;
    int64_t gmRow = outerBase + rowStart * innerSize_ + innerOffset;
    for (int64_t k = 0; k < rows; ++k) {
        DataCopyPad(tileT[k * strideT_], inputGMX[gmRow], copyParams, padParams);
        gmRow += innerSize_;
    }
}

template <typename T>
__aicore__ inline void Softmax<T>::StoreRows(
    int64_t outerBase, int64_t innerOffset, int64_t rowStart, int64_t rows, int64_t cols)
{
    LocalTensor<T> tileT = tileTBuf.Get<T>();
    DataCopyExtParams copyParams(1, (uint32_t)(cols * (int64_t)sizeof(T)), 0, 0, 0);
    int64_t gmRow = outerBase + rowStart * innerSize_ + innerOffset;
    for (int64_t k = 0; k < rows; ++k) {
        DataCopyPad(outputGMY[gmRow], tileT[k * strideT_], copyParams);
        gmRow += innerSize_;
    }
}

template <typename T>
__aicore__ inline void Softmax<T>::ProcessTile(int64_t outer, int64_t innerOffset, int64_t cols)
{
    LocalTensor<float> tileF = tileFBuf.Get<float>();
    LocalTensor<float> vec = vecBuf.Get<float>();
    LocalTensor<float> maxVec = vec[0];
    LocalTensor<float> sumVec = vec[strideF_];
    int64_t outerBase = outer * axisSize_ * innerSize_;

    // 第一趟：按列求最大值
    Duplicate(maxVec, -3.402823466e38f, (int32_t)strideF_);
    for (int64_t r = 0; r < axisSize_; r += axisChunk_) {
        int64_t rows = axisSize_ - r;
        if (rows > axisChunk_) {
            rows = axisChunk_;
        }
        LoadRows(outerBase, innerOffset, r, rows, cols);
        PipeBarrier<PIPE_ALL>();
        CastRowsToFloat(rows, cols, 0);
        for (int64_t k = 0; k < rows; ++k) {
            Max(maxVec, maxVec, tileF[k * strideF_], (int32_t)cols);
        }
        PipeBarrier<PIPE_ALL>();
    }

    // 第二趟：按列求 exp(x - max) 的和
    Duplicate(sumVec, 0.0f, (int32_t)strideF_);
    for (int64_t r = 0; r < axisSize_; r += axisChunk_) {
        int64_t rows = axisSize_ - r;
        if (rows > axisChunk_) {
            rows = axisChunk_;
        }
        LoadRows(outerBase, innerOffset, r, rows, cols);
        PipeBarrier<PIPE_ALL>();
        CastRowsToFloat(rows, cols, 0);
        for (int64_t k = 0; k < rows; ++k) {
            LocalTensor<float> row = tileF[k * strideF_];
            Sub(row, row, maxVec, (int32_t)cols);
            Exp(row, row, (int32_t)cols);
            Add(sumVec, sumVec, row, (int32_t)cols);
        }
        PipeBarrier<PIPE_ALL>();
    }

    // 第三趟：重新计算 exp(x - max) / sum 并写回
    for (int64_t r = 0; r < axisSize_; r += axisChunk_) {
        int64_t rows = axisSize_ - r;
        if (rows > axisChunk_) {
            rows = axisChunk_;
        }
        LoadRows(outerBase, innerOffset, r, rows, cols);
        PipeBarrier<PIPE_ALL>();
        CastRowsToFloat(rows, cols, 0);
        for (int64_t k = 0; k < rows; ++k) {
            LocalTensor<float> row = tileF[k * strideF_];
            Sub(row, row, maxVec, (int32_t)cols);
            Exp(row, row, (int32_t)cols);
            Div(row, row, sumVec, (int32_t)cols);
        }
        CastRowsFromFloat(rows, cols, 0);
        PipeBarrier<PIPE_ALL>();
        StoreRows(outerBase, innerOffset, r, rows, cols);
        PipeBarrier<PIPE_ALL>();
    }
}

template <typename T>
__aicore__ inline void Softmax<T>::Process()
{
    int64_t blockIdx = (int64_t)AscendC::GetBlockIdx();

    if (innerSize_ == 1) {
        int64_t start = blockIdx * blockFactor_;
        if (start >= lineCount_) {
            return;
        }
        int64_t end = start + blockFactor_;
        if (end > lineCount_) {
            end = lineCount_;
        }
        for (int64_t lineIdx = start; lineIdx < end; ++lineIdx) {
            CopyIn(lineIdx);
            Compute(lineIdx);
            CopyOut(lineIdx);
        }
        return;
    }

    int64_t start = blockIdx * blockFactor_;
    if (start >= tileCount_) {
        return;
    }
    int64_t end = start + blockFactor_;
    if (end > tileCount_) {
        end = tileCount_;
    }
    for (int64_t tileIdx = start; tileIdx < end; ++tileIdx) {
        int64_t outer = tileIdx / numInnerTiles_;
        int64_t innerTileIdx = tileIdx - outer * numInnerTiles_;
        int64_t innerOffset = innerTileIdx * innerTile_;
        int64_t cols = innerSize_ - innerOffset;
        if (cols > innerTile_) {
            cols = innerTile_;
        }
        ProcessTile(outer, innerOffset, cols);
    }
}

} // namespace NsSoftmax
#endif // SOFTMAX_H
