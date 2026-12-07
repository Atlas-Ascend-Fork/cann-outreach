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
constexpr float NEG_FLT_MAX = -3.4028234663852886e+38f;
constexpr int64_t UB_BLOCK_SIZE = 32;

template <typename T>
class Softmax {
public:
    __aicore__ inline Softmax(){};

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, const SoftmaxTilingData* tilingData);
    __aicore__ inline void Process();

private:
    // 末轴模式（inner == 1）：行内连续
    __aicore__ inline void CopyIn(int64_t gmOffset, int64_t currentNum);
    __aicore__ inline void CopyOut(int64_t gmOffset, int64_t currentNum);
    __aicore__ inline void Compute(int64_t currentNum);
    __aicore__ inline void ProcessLastAxis();
    __aicore__ inline void ProcessRowChunked(int64_t rowOffset);

    // 内部非末轴模式（inner > 1）：按列块三趟处理
    __aicore__ inline void ProcessInternalAxis();
    __aicore__ inline void ProcessColumnTile(int64_t outerIdx, int64_t colStart, int64_t cols);
    __aicore__ inline void LoadTile(int64_t gmOffset, int64_t rows, int64_t cols, int64_t pitch);
    __aicore__ inline void StoreTile(int64_t gmOffset, int64_t rows, int64_t cols, int64_t pitch);

    // 公共辅助
    __aicore__ inline void TileToFloat(const LocalTensor<float>& dst, const LocalTensor<T>& src, int64_t count);
    __aicore__ inline void FloatToTile(const LocalTensor<T>& dst, const LocalTensor<float>& src, int64_t count);
    __aicore__ inline float SyncScalar(const LocalTensor<float>& src);
    __aicore__ inline int64_t AlignUp32(int64_t bytes)
    {
        return (bytes + UB_BLOCK_SIZE - 1) / UB_BLOCK_SIZE * UB_BLOCK_SIZE;
    }

private:
    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueueX;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outputQueueY;

    TBuf<TPosition::VECCALC> floatBuf_;     // float 中间结果
    TBuf<TPosition::VECCALC> reduceTmpBuf_; // reduce 临时缓冲区
    TBuf<TPosition::VECCALC> reduceValBuf_; // reduce 结果
    TBuf<TPosition::VECCALC> accMaxBuf_;    // 内部非末轴模式：列最大值
    TBuf<TPosition::VECCALC> accSumBuf_;    // 内部非末轴模式：列 exp 和
    TBuf<TPosition::VECCALC> accTmpBuf_;    // 内部非末轴模式：列倒数

    GlobalTensor<T> inputGMX;
    GlobalTensor<T> outputGMY;

    int64_t blockLength_ = 0;  // 每个核处理的工作单元数量
    int64_t ubLength_ = 0;     // 末轴模式单次处理元素上限
    int64_t totalNum_ = 0;     // 总元素数量
    int64_t outer_ = 1;        // 归约轴之前的维度乘积
    int64_t axis_ = 1;         // 归约轴长度
    int64_t inner_ = 1;        // 归约轴之后的维度乘积
    int64_t chunkA_ = 1;       // 内部非末轴模式：单次搬运行数
    int64_t chunkB_ = 1;       // 内部非末轴模式：单次搬运列数
    int64_t lastAxis_ = 1;     // 1: 归约轴为末轴；0: 内部非末轴
};

template <typename T>
__aicore__ inline void Softmax<T>::Init(GM_ADDR x, GM_ADDR y, const SoftmaxTilingData* tilingData)
{
    totalNum_ = tilingData->totalNum;
    outer_ = tilingData->outer;
    axis_ = tilingData->axis;
    inner_ = tilingData->inner;
    chunkA_ = tilingData->chunkA;
    chunkB_ = tilingData->chunkB;
    lastAxis_ = tilingData->lastAxis;
    blockLength_ = tilingData->blockFactor;
    ubLength_ = tilingData->ubFactor;

    if (outer_ < 1) {
        outer_ = 1;
    }
    if (axis_ < 1) {
        axis_ = 1;
    }
    if (inner_ < 1) {
        inner_ = 1;
    }
    if (chunkA_ < 1) {
        chunkA_ = 1;
    }
    if (chunkB_ < 1) {
        chunkB_ = 1;
    }
    if (chunkB_ > inner_) {
        chunkB_ = inner_;
    }
    if (ubLength_ < 1) {
        ubLength_ = 1;
    }
    if (ubLength_ > axis_) {
        ubLength_ = axis_;
    }
    if (blockLength_ < 1) {
        blockLength_ = 1;
    }

    if (totalNum_ <= 0) {
        return;
    }
    inputGMX.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x), totalNum_);
    outputGMY.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(y), totalNum_);

    if (lastAxis_ == 1) {
        uint32_t tileBytes = static_cast<uint32_t>(AlignUp32(ubLength_ * static_cast<int64_t>(sizeof(T))));
        uint32_t floatBytes = static_cast<uint32_t>(AlignUp32(ubLength_ * 4));
        uint32_t tmpBytes = (floatBytes < 1024U) ? 1024U : floatBytes;
        pipe.InitBuffer(inputQueueX, 1, tileBytes);
        pipe.InitBuffer(outputQueueY, 1, tileBytes);
        pipe.InitBuffer(floatBuf_, floatBytes);
        pipe.InitBuffer(reduceTmpBuf_, tmpBytes);
        pipe.InitBuffer(reduceValBuf_, 32);
    } else {
        // 行按 32B 对齐的 pitch 存放，缓冲区需按对齐后的列数分配
        int64_t alignedCols =
            AlignUp32(chunkB_ * static_cast<int64_t>(sizeof(T))) / static_cast<int64_t>(sizeof(T));
        int64_t tileElems = chunkA_ * alignedCols;
        uint32_t tileBytes = static_cast<uint32_t>(AlignUp32(tileElems * static_cast<int64_t>(sizeof(T))));
        uint32_t floatBytes = static_cast<uint32_t>(AlignUp32(tileElems * 4));
        uint32_t colBytes = static_cast<uint32_t>(AlignUp32(chunkB_ * 4));
        pipe.InitBuffer(inputQueueX, 1, tileBytes);
        pipe.InitBuffer(outputQueueY, 1, tileBytes);
        pipe.InitBuffer(floatBuf_, floatBytes);
        pipe.InitBuffer(accMaxBuf_, colBytes);
        pipe.InitBuffer(accSumBuf_, colBytes);
        pipe.InitBuffer(accTmpBuf_, colBytes);
    }
}

template <typename T>
__aicore__ inline void Softmax<T>::CopyIn(int64_t gmOffset, int64_t currentNum)
{
    LocalTensor<T> xT = inputQueueX.AllocTensor<T>();
    DataCopyExtParams params{1, static_cast<uint32_t>(currentNum * static_cast<int64_t>(sizeof(T))), 0, 0, 0};
    DataCopyPadExtParams<T> padParams{false, 0, 0, 0};
    DataCopyPad(xT, inputGMX[gmOffset], params, padParams);
    inputQueueX.EnQue(xT);
}

template <typename T>
__aicore__ inline void Softmax<T>::CopyOut(int64_t gmOffset, int64_t currentNum)
{
    LocalTensor<T> yT = outputQueueY.DeQue<T>();
    DataCopyExtParams params{1, static_cast<uint32_t>(currentNum * static_cast<int64_t>(sizeof(T))), 0, 0, 0};
    DataCopyPad(outputGMY[gmOffset], yT, params);
    outputQueueY.FreeTensor(yT);
}

template <typename T>
__aicore__ inline void Softmax<T>::TileToFloat(const LocalTensor<float>& dst, const LocalTensor<T>& src, int64_t count)
{
    if constexpr (IsSameType<T, float>::value) {
        Adds(dst, src, 0.0f, static_cast<int32_t>(count));
    } else {
        Cast<float, T>(dst, src, RoundMode::CAST_NONE, static_cast<uint32_t>(count));
    }
}

template <typename T>
__aicore__ inline void Softmax<T>::FloatToTile(const LocalTensor<T>& dst, const LocalTensor<float>& src, int64_t count)
{
    if constexpr (IsSameType<T, float>::value) {
        Adds(dst, src, 0.0f, static_cast<int32_t>(count));
    } else {
        Cast<T, float>(dst, src, RoundMode::CAST_RINT, static_cast<uint32_t>(count));
    }
}

template <typename T>
__aicore__ inline float Softmax<T>::SyncScalar(const LocalTensor<float>& src)
{
    event_t eventIdVToS = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_S));
    SetFlag<HardEvent::V_S>(eventIdVToS);
    WaitFlag<HardEvent::V_S>(eventIdVToS);
    return src.GetValue(0);
}

template <typename T>
__aicore__ inline void Softmax<T>::Compute(int64_t currentNum)
{
    LocalTensor<T> xT = inputQueueX.DeQue<T>();
    LocalTensor<float> fl = floatBuf_.Get<float>();
    LocalTensor<float> red = reduceValBuf_.Get<float>();
    LocalTensor<float> tmp = reduceTmpBuf_.Get<float>();

    TileToFloat(fl, xT, currentNum);
    ReduceMax(red, fl, tmp, static_cast<int32_t>(currentNum));
    float maxVal = SyncScalar(red);
    Adds(fl, fl, -maxVal, static_cast<int32_t>(currentNum));
    Exp(fl, fl, static_cast<int32_t>(currentNum));
    ReduceSum(red, fl, tmp, static_cast<int32_t>(currentNum));
    float sumVal = SyncScalar(red);
    Muls(fl, fl, 1.0f / sumVal, static_cast<int32_t>(currentNum));

    LocalTensor<T> yT = outputQueueY.AllocTensor<T>();
    FloatToTile(yT, fl, currentNum);
    outputQueueY.EnQue(yT);

    inputQueueX.FreeTensor(xT);
}

template <typename T>
__aicore__ inline void Softmax<T>::ProcessLastAxis()
{
    int64_t blockIdx = static_cast<int64_t>(GetBlockIdx());
    int64_t start = blockIdx * blockLength_;
    if (start >= outer_) {
        return;
    }
    int64_t end = start + blockLength_;
    if (end > outer_) {
        end = outer_;
    }
    for (int64_t row = start; row < end; ++row) {
        int64_t rowOffset = row * axis_;
        if (axis_ <= ubLength_) {
            CopyIn(rowOffset, axis_);
            Compute(axis_);
            CopyOut(rowOffset, axis_);
        } else {
            ProcessRowChunked(rowOffset);
        }
    }
}

template <typename T>
__aicore__ inline void Softmax<T>::ProcessRowChunked(int64_t rowOffset)
{
    LocalTensor<float> fl = floatBuf_.Get<float>();
    LocalTensor<float> red = reduceValBuf_.Get<float>();
    LocalTensor<float> tmp = reduceTmpBuf_.Get<float>();

    // 第一遍：行内最大值
    float maxVal = NEG_FLT_MAX;
    for (int64_t c0 = 0; c0 < axis_; c0 += ubLength_) {
        int64_t n = axis_ - c0;
        if (n > ubLength_) {
            n = ubLength_;
        }
        CopyIn(rowOffset + c0, n);
        LocalTensor<T> xT = inputQueueX.DeQue<T>();
        TileToFloat(fl, xT, n);
        ReduceMax(red, fl, tmp, static_cast<int32_t>(n));
        float chunkMax = SyncScalar(red);
        if (chunkMax > maxVal) {
            maxVal = chunkMax;
        }
        inputQueueX.FreeTensor(xT);
    }

    // 第二遍：sum(exp(x - max))
    float sumVal = 0.0f;
    for (int64_t c0 = 0; c0 < axis_; c0 += ubLength_) {
        int64_t n = axis_ - c0;
        if (n > ubLength_) {
            n = ubLength_;
        }
        CopyIn(rowOffset + c0, n);
        LocalTensor<T> xT = inputQueueX.DeQue<T>();
        TileToFloat(fl, xT, n);
        Adds(fl, fl, -maxVal, static_cast<int32_t>(n));
        Exp(fl, fl, static_cast<int32_t>(n));
        ReduceSum(red, fl, tmp, static_cast<int32_t>(n));
        sumVal += SyncScalar(red);
        inputQueueX.FreeTensor(xT);
    }
    float invSum = 1.0f / sumVal;

    // 第三遍：归一化写回
    for (int64_t c0 = 0; c0 < axis_; c0 += ubLength_) {
        int64_t n = axis_ - c0;
        if (n > ubLength_) {
            n = ubLength_;
        }
        CopyIn(rowOffset + c0, n);
        LocalTensor<T> xT = inputQueueX.DeQue<T>();
        LocalTensor<T> yT = outputQueueY.AllocTensor<T>();
        TileToFloat(fl, xT, n);
        Adds(fl, fl, -maxVal, static_cast<int32_t>(n));
        Exp(fl, fl, static_cast<int32_t>(n));
        Muls(fl, fl, invSum, static_cast<int32_t>(n));
        FloatToTile(yT, fl, n);
        outputQueueY.EnQue(yT);
        inputQueueX.FreeTensor(xT);
        CopyOut(rowOffset + c0, n);
    }
}

template <typename T>
__aicore__ inline void Softmax<T>::ProcessInternalAxis()
{
    int64_t blockIdx = static_cast<int64_t>(GetBlockIdx());
    int64_t colTiles = (inner_ + chunkB_ - 1) / chunkB_;
    int64_t units = outer_ * colTiles;
    int64_t start = blockIdx * blockLength_;
    if (start >= units) {
        return;
    }
    int64_t end = start + blockLength_;
    if (end > units) {
        end = units;
    }
    for (int64_t unit = start; unit < end; ++unit) {
        int64_t outerIdx = unit / colTiles;
        int64_t colStart = (unit % colTiles) * chunkB_;
        int64_t cols = inner_ - colStart;
        if (cols > chunkB_) {
            cols = chunkB_;
        }
        ProcessColumnTile(outerIdx, colStart, cols);
    }
}

template <typename T>
__aicore__ inline void Softmax<T>::ProcessColumnTile(int64_t outerIdx, int64_t colStart, int64_t cols)
{
    int64_t pitch = AlignUp32(cols * static_cast<int64_t>(sizeof(T))) / static_cast<int64_t>(sizeof(T));
    int64_t gmBase = outerIdx * axis_ * inner_ + colStart;

    LocalTensor<float> fl = floatBuf_.Get<float>();
    LocalTensor<float> maxAcc = accMaxBuf_.Get<float>();
    LocalTensor<float> sumAcc = accSumBuf_.Get<float>();
    LocalTensor<float> tmpAcc = accTmpBuf_.Get<float>();

    // 第一遍：列方向最大值
    Duplicate(maxAcc, NEG_FLT_MAX, static_cast<int32_t>(cols));
    for (int64_t r0 = 0; r0 < axis_; r0 += chunkA_) {
        int64_t rows = axis_ - r0;
        if (rows > chunkA_) {
            rows = chunkA_;
        }
        LoadTile(gmBase + r0 * inner_, rows, cols, pitch);
        LocalTensor<T> xT = inputQueueX.DeQue<T>();
        TileToFloat(fl, xT, rows * pitch);
        for (int64_t r = 0; r < rows; ++r) {
            Max(maxAcc, maxAcc, fl[r * pitch], static_cast<int32_t>(cols));
        }
        inputQueueX.FreeTensor(xT);
    }

    // 第二遍：列方向 sum(exp(x - max))
    Duplicate(sumAcc, 0.0f, static_cast<int32_t>(cols));
    for (int64_t r0 = 0; r0 < axis_; r0 += chunkA_) {
        int64_t rows = axis_ - r0;
        if (rows > chunkA_) {
            rows = chunkA_;
        }
        LoadTile(gmBase + r0 * inner_, rows, cols, pitch);
        LocalTensor<T> xT = inputQueueX.DeQue<T>();
        TileToFloat(fl, xT, rows * pitch);
        for (int64_t r = 0; r < rows; ++r) {
            Sub(fl[r * pitch], fl[r * pitch], maxAcc, static_cast<int32_t>(cols));
            Exp(fl[r * pitch], fl[r * pitch], static_cast<int32_t>(cols));
            Add(sumAcc, sumAcc, fl[r * pitch], static_cast<int32_t>(cols));
        }
        inputQueueX.FreeTensor(xT);
    }

    // 列方向乘子 1 / sum
    Duplicate(tmpAcc, 1.0f, static_cast<int32_t>(cols));
    Div(tmpAcc, tmpAcc, sumAcc, static_cast<int32_t>(cols));

    // 第三遍：归一化写回
    for (int64_t r0 = 0; r0 < axis_; r0 += chunkA_) {
        int64_t rows = axis_ - r0;
        if (rows > chunkA_) {
            rows = chunkA_;
        }
        LoadTile(gmBase + r0 * inner_, rows, cols, pitch);
        LocalTensor<T> xT = inputQueueX.DeQue<T>();
        LocalTensor<T> yT = outputQueueY.AllocTensor<T>();
        TileToFloat(fl, xT, rows * pitch);
        for (int64_t r = 0; r < rows; ++r) {
            Sub(fl[r * pitch], fl[r * pitch], maxAcc, static_cast<int32_t>(cols));
            Exp(fl[r * pitch], fl[r * pitch], static_cast<int32_t>(cols));
            Mul(fl[r * pitch], fl[r * pitch], tmpAcc, static_cast<int32_t>(cols));
        }
        FloatToTile(yT, fl, rows * pitch);
        outputQueueY.EnQue(yT);
        inputQueueX.FreeTensor(xT);
        StoreTile(gmBase + r0 * inner_, rows, cols, pitch);
    }
}

template <typename T>
__aicore__ inline void Softmax<T>::LoadTile(int64_t gmOffset, int64_t rows, int64_t cols, int64_t pitch)
{
    LocalTensor<T> xT = inputQueueX.AllocTensor<T>();
    int64_t blockLen = cols * static_cast<int64_t>(sizeof(T));
    int64_t srcGap = (inner_ - cols) * static_cast<int64_t>(sizeof(T));
    if ((blockLen % UB_BLOCK_SIZE == 0) && (rows > 1)) {
        DataCopyExtParams params{static_cast<uint16_t>(rows), static_cast<uint32_t>(blockLen),
                                 static_cast<uint32_t>(srcGap), 0, 0};
        DataCopyPadExtParams<T> padParams{false, 0, 0, 0};
        DataCopyPad(xT, inputGMX[gmOffset], params, padParams);
    } else {
        DataCopyExtParams params{1, static_cast<uint32_t>(blockLen), 0, 0, 0};
        DataCopyPadExtParams<T> padParams{false, 0, 0, 0};
        for (int64_t r = 0; r < rows; ++r) {
            DataCopyPad(xT[r * pitch], inputGMX[gmOffset + r * inner_], params, padParams);
        }
    }
    inputQueueX.EnQue(xT);
}

template <typename T>
__aicore__ inline void Softmax<T>::StoreTile(int64_t gmOffset, int64_t rows, int64_t cols, int64_t pitch)
{
    LocalTensor<T> yT = outputQueueY.DeQue<T>();
    int64_t blockLen = cols * static_cast<int64_t>(sizeof(T));
    int64_t dstGap = (inner_ - cols) * static_cast<int64_t>(sizeof(T));
    if ((blockLen % UB_BLOCK_SIZE == 0) && (rows > 1)) {
        DataCopyExtParams params{static_cast<uint16_t>(rows), static_cast<uint32_t>(blockLen), 0,
                                 static_cast<uint32_t>(dstGap), 0};
        DataCopyPad(outputGMY[gmOffset], yT, params);
    } else {
        DataCopyExtParams params{1, static_cast<uint32_t>(blockLen), 0, 0, 0};
        for (int64_t r = 0; r < rows; ++r) {
            DataCopyPad(outputGMY[gmOffset + r * inner_], yT[r * pitch], params);
        }
    }
    outputQueueY.FreeTensor(yT);
}

template <typename T>
__aicore__ inline void Softmax<T>::Process()
{
    if (totalNum_ <= 0) {
        return;
    }
    if (lastAxis_ == 1) {
        ProcessLastAxis();
    } else {
        ProcessInternalAxis();
    }
}

} // namespace NsSoftmax
#endif // SOFTMAX_H
