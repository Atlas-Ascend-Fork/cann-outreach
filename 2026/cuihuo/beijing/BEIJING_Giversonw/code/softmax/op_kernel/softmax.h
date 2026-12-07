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
constexpr int64_t SMX_BLOCK_BYTES = 32;          // UB 最小对齐字节数
constexpr int32_t SMX_REDUCE_VEC_ELEMS = 8;      // 归约累加向量固定 8 个 float（32B）
constexpr int32_t SMX_MAX_ROWS_PER_COPY = 4095;  // DataCopyPad blockCount 上限
constexpr float SMX_NEG_MAX = -3.402823466e38f;  // -FLT_MAX，作为求最大值初值

__aicore__ inline int64_t SmxCeilDiv(int64_t a, int64_t b)
{
    return (b == 0) ? a : (a + b - 1) / b;
}

__aicore__ inline int64_t SmxCeilAlign(int64_t a, int64_t b)
{
    return SmxCeilDiv(a, b) * b;
}

// 向上对齐到 32B
__aicore__ inline int64_t SmxAlignBytes(int64_t bytes)
{
    return SmxCeilAlign(bytes, SMX_BLOCK_BYTES);
}

template <typename A, typename B>
struct SmxIsSame {
    static constexpr bool value = false;
};
template <typename A>
struct SmxIsSame<A, A> {
    static constexpr bool value = true;
};

// 数据类型特征：元素字节数 + 与 float 互转的 RoundMode
template <typename T>
struct SoftmaxTypeTraits;

template <>
struct SoftmaxTypeTraits<half> {
    static constexpr int64_t TypeSize() { return 2; }
    static constexpr RoundMode ToFloatMode() { return RoundMode::CAST_NONE; }
    static constexpr RoundMode FromFloatMode() { return RoundMode::CAST_RINT; }
};

template <>
struct SoftmaxTypeTraits<float> {
    static constexpr int64_t TypeSize() { return 4; }
    static constexpr RoundMode ToFloatMode() { return RoundMode::CAST_NONE; }
    static constexpr RoundMode FromFloatMode() { return RoundMode::CAST_NONE; }
};

template <>
struct SoftmaxTypeTraits<bfloat16_t> {
    static constexpr int64_t TypeSize() { return 2; }
    static constexpr RoundMode ToFloatMode() { return RoundMode::CAST_NONE; }
    static constexpr RoundMode FromFloatMode() { return RoundMode::CAST_RINT; }
};

// 输入转为 float
template <typename T>
__aicore__ inline void SmxToFloat(const LocalTensor<float>& dst, const LocalTensor<T>& src, int64_t count)
{
    if constexpr (SmxIsSame<T, float>::value) {
        Adds(dst, src, 0.0f, static_cast<int32_t>(count));
    } else {
        Cast(dst, src, SoftmaxTypeTraits<T>::ToFloatMode(), static_cast<uint32_t>(count));
    }
}

// float 转回输出类型
template <typename T>
__aicore__ inline void SmxFromFloat(const LocalTensor<T>& dst, const LocalTensor<float>& src, int64_t count)
{
    if constexpr (SmxIsSame<T, float>::value) {
        Adds(dst, src, 0.0f, static_cast<int32_t>(count));
    } else {
        Cast(dst, src, SoftmaxTypeTraits<T>::FromFloatMode(), static_cast<uint32_t>(count));
    }
}

template <typename T>
class Softmax {
public:
    __aicore__ inline Softmax(){};

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, const SoftmaxTilingData* tilingData);
    __aicore__ inline void Process();

private:
    // 行路径：innerSize <= 1，逐行（或分块）沿 axis 计算
    __aicore__ inline void ProcessRow(int64_t outerIndex);
    __aicore__ inline void CopyInRow(int64_t gmOffset, int64_t count);
    __aicore__ inline void CopyOutRow(int64_t gmOffset, int64_t count);
    // 通用路径：innerSize > 1，按 lane 分块，多行一起计算
    __aicore__ inline void ProcessGeneral(int64_t outerIndex);
    __aicore__ inline void CopyInRows(int64_t gmBase, int64_t laneOffset, int64_t rowOffset, int64_t rows,
                                      int64_t laneWidth, int64_t rowStride, bool contiguous);
    __aicore__ inline void CopyOutRows(int64_t gmBase, int64_t laneOffset, int64_t rowOffset, int64_t rows,
                                       int64_t laneWidth, int64_t rowStride);
    // 读取 Reduce 标量结果（V -> S 同步）
    __aicore__ inline float ReadReduceScalar(const LocalTensor<float>& src);

private:
    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueueX;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outputQueueY;

    TBuf<TPosition::VECCALC> fp32Buf_;
    TBuf<TPosition::VECCALC> reduceTmpBuf_;
    TBuf<TPosition::VECCALC> reduceAccBuf_;
    TBuf<TPosition::VECCALC> reduceChunkBuf_;
    TBuf<TPosition::VECCALC> reduceSumBuf_;
    TBuf<TPosition::VECCALC> maxVecBuf_;
    TBuf<TPosition::VECCALC> sumVecBuf_;

    GlobalTensor<T> inputGMX;
    GlobalTensor<T> outputGMY;

    int64_t totalNum_ = 0;    // 总元素数
    int64_t outerSize_ = 0;   // dim 之前各维乘积
    int64_t axisSize_ = 0;    // softmax 轴长度
    int64_t innerSize_ = 1;   // dim 之后各维乘积
    int64_t blockOuter_ = 1;  // 每核处理的外层数量
    int64_t startOuter_ = 0;
    int64_t endOuter_ = 0;
    int64_t tileElems_ = 0;  // 行路径单次处理元素数
    int64_t laneCap_ = 0;    // 通用路径单次处理 inner 元素数
    int64_t chunkRows_ = 0;  // 通用路径单次处理行数
    bool useRowPath_ = true;
};

template <typename T>
__aicore__ inline void Softmax<T>::Init(GM_ADDR x, GM_ADDR y, const SoftmaxTilingData* tilingData)
{
    totalNum_ = tilingData->totalNum;
    outerSize_ = tilingData->outerSize;
    axisSize_ = tilingData->axisSize;
    innerSize_ = tilingData->innerSize;
    blockOuter_ = tilingData->blockOuter;
    tileElems_ = tilingData->tileElems;
    laneCap_ = tilingData->laneCap;
    chunkRows_ = tilingData->chunkRows;

    // 兼容旧版 tiling（未填充新增字段）：按一维整体 softmax 处理
    if (axisSize_ <= 0) {
        outerSize_ = 1;
        axisSize_ = totalNum_;
        innerSize_ = 1;
        blockOuter_ = 1;
        tileElems_ = (tilingData->ubFactor > 0) ? tilingData->ubFactor : totalNum_;
        laneCap_ = 0;
        chunkRows_ = 0;
    }
    useRowPath_ = (innerSize_ <= 1);
    if (useRowPath_) {
        innerSize_ = 1;
    }

    startOuter_ = static_cast<int64_t>(GetBlockIdx()) * blockOuter_;
    endOuter_ = startOuter_ + blockOuter_;
    if (startOuter_ > outerSize_) {
        startOuter_ = outerSize_;
    }
    if (endOuter_ > outerSize_) {
        endOuter_ = outerSize_;
    }

    if (totalNum_ <= 0) {
        return;  // 空张量，无需分配 UB
    }

    const int64_t typeSize = SoftmaxTypeTraits<T>::TypeSize();
    const int64_t alignElems = SMX_BLOCK_BYTES / typeSize;
    if (useRowPath_) {
        if (tileElems_ <= 0) {
            tileElems_ = axisSize_;
        }
        const uint32_t typeBytes = static_cast<uint32_t>(SmxAlignBytes(tileElems_ * typeSize));
        const uint32_t fp32Bytes = static_cast<uint32_t>(SmxAlignBytes(tileElems_ * 4));
        // ReduceMax 的临时 buffer：每个 repeat 产生 2 个中间结果
        const int64_t reduceTmpElems = SmxCeilAlign(SmxCeilDiv(tileElems_, 64) * 2, 8);
        const uint32_t tmpBytes = static_cast<uint32_t>(SmxAlignBytes(reduceTmpElems * 4));
        pipe.InitBuffer(inputQueueX, 1, typeBytes);
        pipe.InitBuffer(outputQueueY, 1, typeBytes);
        pipe.InitBuffer(fp32Buf_, fp32Bytes);
        pipe.InitBuffer(reduceTmpBuf_, tmpBytes);
        pipe.InitBuffer(reduceAccBuf_, static_cast<uint32_t>(SmxAlignBytes(SMX_REDUCE_VEC_ELEMS * 4)));
        pipe.InitBuffer(reduceChunkBuf_, static_cast<uint32_t>(SmxAlignBytes(SMX_REDUCE_VEC_ELEMS * 4)));
        pipe.InitBuffer(reduceSumBuf_, static_cast<uint32_t>(SmxAlignBytes(SMX_REDUCE_VEC_ELEMS * 4)));
    } else {
        if (laneCap_ <= 0) {
            laneCap_ = (innerSize_ < alignElems) ? innerSize_ : alignElems;
        }
        if (chunkRows_ <= 0) {
            chunkRows_ = 1;
        }
        if (chunkRows_ > SMX_MAX_ROWS_PER_COPY) {
            chunkRows_ = SMX_MAX_ROWS_PER_COPY;  // DataCopyPad blockCount 上限
        }
        const int64_t rowStrideMax = SmxCeilAlign(laneCap_, alignElems);
        const uint32_t typeBytes = static_cast<uint32_t>(SmxAlignBytes(chunkRows_ * rowStrideMax * typeSize));
        const uint32_t fp32Bytes = static_cast<uint32_t>(SmxAlignBytes(chunkRows_ * rowStrideMax * 4));
        const uint32_t vecBytes = static_cast<uint32_t>(SmxAlignBytes(laneCap_ * 4));
        pipe.InitBuffer(inputQueueX, 1, typeBytes);
        pipe.InitBuffer(outputQueueY, 1, typeBytes);
        pipe.InitBuffer(fp32Buf_, fp32Bytes);
        pipe.InitBuffer(maxVecBuf_, vecBytes);
        pipe.InitBuffer(sumVecBuf_, vecBytes);
    }

    const int64_t gmLen = (totalNum_ > 0) ? totalNum_ : 1;
    inputGMX.SetGlobalBuffer((__gm__ T*)x, gmLen);
    outputGMY.SetGlobalBuffer((__gm__ T*)y, gmLen);
}

template <typename T>
__aicore__ inline float Softmax<T>::ReadReduceScalar(const LocalTensor<float>& src)
{
    event_t eventId = static_cast<event_t>(pipe.FetchEventID(HardEvent::V_S));
    SetFlag<HardEvent::V_S>(eventId);
    WaitFlag<HardEvent::V_S>(eventId);
    return src.GetValue(0);
}

template <typename T>
__aicore__ inline void Softmax<T>::CopyInRow(int64_t gmOffset, int64_t count)
{
    LocalTensor<T> xLocal = inputQueueX.AllocTensor<T>();
    DataCopyPadExtParams<T> padParams;
    DataCopyExtParams copyParams{1, static_cast<uint32_t>(count * SoftmaxTypeTraits<T>::TypeSize()), 0, 0, 0};
    DataCopyPad(xLocal, inputGMX[static_cast<uint64_t>(gmOffset)], copyParams, padParams);
    inputQueueX.EnQue(xLocal);
}

template <typename T>
__aicore__ inline void Softmax<T>::CopyOutRow(int64_t gmOffset, int64_t count)
{
    LocalTensor<float> fpLocal = fp32Buf_.Get<float>();
    LocalTensor<T> yLocal = outputQueueY.AllocTensor<T>();
    SmxFromFloat(yLocal, fpLocal, count);
    outputQueueY.EnQue(yLocal);
    yLocal = outputQueueY.DeQue<T>();
    DataCopyExtParams copyParams{1, static_cast<uint32_t>(count * SoftmaxTypeTraits<T>::TypeSize()), 0, 0, 0};
    DataCopyPad(outputGMY[static_cast<uint64_t>(gmOffset)], yLocal, copyParams);
    outputQueueY.FreeTensor(yLocal);
}

// 行路径：沿 axis 分块搬入，三遍扫描（max / sum / 归一化），标量参与后续向量运算
template <typename T>
__aicore__ inline void Softmax<T>::ProcessRow(int64_t outerIndex)
{
    const int64_t gmBase = outerIndex * axisSize_;
    LocalTensor<float> fpLocal = fp32Buf_.Get<float>();
    LocalTensor<float> tmpLocal = reduceTmpBuf_.Get<float>();
    LocalTensor<float> accLocal = reduceAccBuf_.Get<float>();
    LocalTensor<float> chunkLocal = reduceChunkBuf_.Get<float>();
    LocalTensor<float> sumLocal = reduceSumBuf_.Get<float>();

    // 第一遍：求 axis 上的最大值
    Duplicate(accLocal, SMX_NEG_MAX, SMX_REDUCE_VEC_ELEMS);
    PipeBarrier<PIPE_V>();
    int64_t offset = 0;
    while (offset < axisSize_) {
        int64_t count = axisSize_ - offset;
        if (count > tileElems_) {
            count = tileElems_;
        }
        CopyInRow(gmBase + offset, count);
        LocalTensor<T> xLocal = inputQueueX.DeQue<T>();
        SmxToFloat(fpLocal, xLocal, count);
        PipeBarrier<PIPE_V>();
        ReduceMax(chunkLocal, fpLocal, tmpLocal, static_cast<int32_t>(count), false);
        PipeBarrier<PIPE_V>();
        Max(accLocal, accLocal, chunkLocal, 1);
        PipeBarrier<PIPE_V>();
        inputQueueX.FreeTensor(xLocal);
        offset += count;
    }
    const float maxValue = ReadReduceScalar(accLocal);
    const float negMaxValue = -maxValue;

    // 第二遍：求 sum(exp(x - max))
    Duplicate(sumLocal, 0.0f, SMX_REDUCE_VEC_ELEMS);
    PipeBarrier<PIPE_V>();
    offset = 0;
    while (offset < axisSize_) {
        int64_t count = axisSize_ - offset;
        if (count > tileElems_) {
            count = tileElems_;
        }
        CopyInRow(gmBase + offset, count);
        LocalTensor<T> xLocal = inputQueueX.DeQue<T>();
        SmxToFloat(fpLocal, xLocal, count);
        PipeBarrier<PIPE_V>();
        Adds(fpLocal, fpLocal, negMaxValue, static_cast<int32_t>(count));
        PipeBarrier<PIPE_V>();
        Exp(fpLocal, fpLocal, static_cast<int32_t>(count));
        PipeBarrier<PIPE_V>();
        ReduceSum(chunkLocal, fpLocal, tmpLocal, static_cast<int32_t>(count));
        PipeBarrier<PIPE_V>();
        Add(sumLocal, sumLocal, chunkLocal, 1);
        PipeBarrier<PIPE_V>();
        inputQueueX.FreeTensor(xLocal);
        offset += count;
    }
    const float sumValue = ReadReduceScalar(sumLocal);
    const float invSumValue = 1.0f / sumValue;

    // 第三遍：y = exp(x - max) / sum
    offset = 0;
    while (offset < axisSize_) {
        int64_t count = axisSize_ - offset;
        if (count > tileElems_) {
            count = tileElems_;
        }
        CopyInRow(gmBase + offset, count);
        LocalTensor<T> xLocal = inputQueueX.DeQue<T>();
        SmxToFloat(fpLocal, xLocal, count);
        PipeBarrier<PIPE_V>();
        Adds(fpLocal, fpLocal, negMaxValue, static_cast<int32_t>(count));
        PipeBarrier<PIPE_V>();
        Exp(fpLocal, fpLocal, static_cast<int32_t>(count));
        PipeBarrier<PIPE_V>();
        Muls(fpLocal, fpLocal, invSumValue, static_cast<int32_t>(count));
        PipeBarrier<PIPE_V>();
        inputQueueX.FreeTensor(xLocal);
        CopyOutRow(gmBase + offset, count);
        offset += count;
    }
}

template <typename T>
__aicore__ inline void Softmax<T>::CopyInRows(int64_t gmBase, int64_t laneOffset, int64_t rowOffset, int64_t rows,
                                              int64_t laneWidth, int64_t rowStride, bool contiguous)
{
    LocalTensor<T> xLocal = inputQueueX.AllocTensor<T>();
    DataCopyPadExtParams<T> padParams;
    const uint32_t laneBytes = static_cast<uint32_t>(laneWidth * SoftmaxTypeTraits<T>::TypeSize());
    if (contiguous) {
        // lane 覆盖整个 inner，多行数据在 GM 上连续，可一次多 burst 搬入
        DataCopyExtParams copyParams{static_cast<uint16_t>(rows), laneBytes, 0, 0, 0};
        DataCopyPad(xLocal, inputGMX[static_cast<uint64_t>(gmBase + rowOffset * innerSize_)], copyParams, padParams);
    } else {
        // 每个 lane 在 GM 上按 inner 跨行，逐行搬入
        for (int64_t row = 0; row < rows; ++row) {
            const int64_t gmOffset = gmBase + (rowOffset + row) * innerSize_ + laneOffset;
            const int32_t dstOffset = static_cast<int32_t>(row * rowStride);
            DataCopyExtParams copyParams{1, laneBytes, 0, 0, 0};
            DataCopyPad(xLocal[dstOffset], inputGMX[static_cast<uint64_t>(gmOffset)], copyParams, padParams);
        }
    }
    inputQueueX.EnQue(xLocal);
}

template <typename T>
__aicore__ inline void Softmax<T>::CopyOutRows(int64_t gmBase, int64_t laneOffset, int64_t rowOffset, int64_t rows,
                                               int64_t laneWidth, int64_t rowStride)
{
    LocalTensor<float> fpLocal = fp32Buf_.Get<float>();
    LocalTensor<T> yLocal = outputQueueY.AllocTensor<T>();
    SmxFromFloat(yLocal, fpLocal, rows * rowStride);
    outputQueueY.EnQue(yLocal);
    yLocal = outputQueueY.DeQue<T>();
    const uint32_t laneBytes = static_cast<uint32_t>(laneWidth * SoftmaxTypeTraits<T>::TypeSize());
    for (int64_t row = 0; row < rows; ++row) {
        const int64_t gmOffset = gmBase + (rowOffset + row) * innerSize_ + laneOffset;
        const int32_t srcOffset = static_cast<int32_t>(row * rowStride);
        DataCopyExtParams copyParams{1, laneBytes, 0, 0, 0};
        DataCopyPad(outputGMY[static_cast<uint64_t>(gmOffset)], yLocal[srcOffset], copyParams);
    }
    outputQueueY.FreeTensor(yLocal);
}

// 通用路径：把 inner 维按 lane 分块，每块内对 axis 方向逐行做 max/sum/归一化
template <typename T>
__aicore__ inline void Softmax<T>::ProcessGeneral(int64_t outerIndex)
{
    const int64_t typeSize = SoftmaxTypeTraits<T>::TypeSize();
    const int64_t alignElems = SMX_BLOCK_BYTES / typeSize;
    const int64_t gmBase = outerIndex * axisSize_ * innerSize_;
    LocalTensor<float> fpLocal = fp32Buf_.Get<float>();
    LocalTensor<float> maxVec = maxVecBuf_.Get<float>();
    LocalTensor<float> sumVec = sumVecBuf_.Get<float>();

    for (int64_t laneOffset = 0; laneOffset < innerSize_; laneOffset += laneCap_) {
        int64_t laneWidth = innerSize_ - laneOffset;
        if (laneWidth > laneCap_) {
            laneWidth = laneCap_;
        }
        const int64_t rowStride = SmxCeilAlign(laneWidth, alignElems);
        const bool contiguous = (laneWidth == innerSize_);
        const int32_t laneCount = static_cast<int32_t>(laneWidth);

        // 第一遍：逐行求最大值
        Duplicate(maxVec, SMX_NEG_MAX, laneCount);
        PipeBarrier<PIPE_V>();
        for (int64_t rowOffset = 0; rowOffset < axisSize_; rowOffset += chunkRows_) {
            int64_t rows = axisSize_ - rowOffset;
            if (rows > chunkRows_) {
                rows = chunkRows_;
            }
            CopyInRows(gmBase, laneOffset, rowOffset, rows, laneWidth, rowStride, contiguous);
            LocalTensor<T> xLocal = inputQueueX.DeQue<T>();
            SmxToFloat(fpLocal, xLocal, rows * rowStride);
            PipeBarrier<PIPE_V>();
            for (int64_t row = 0; row < rows; ++row) {
                const int32_t rowOffsetElems = static_cast<int32_t>(row * rowStride);
                Max(maxVec, maxVec, fpLocal[rowOffsetElems], laneCount);
                PipeBarrier<PIPE_V>();
            }
            inputQueueX.FreeTensor(xLocal);
        }

        // 第二遍：逐行求 sum(exp(x - max))
        Duplicate(sumVec, 0.0f, laneCount);
        PipeBarrier<PIPE_V>();
        for (int64_t rowOffset = 0; rowOffset < axisSize_; rowOffset += chunkRows_) {
            int64_t rows = axisSize_ - rowOffset;
            if (rows > chunkRows_) {
                rows = chunkRows_;
            }
            CopyInRows(gmBase, laneOffset, rowOffset, rows, laneWidth, rowStride, contiguous);
            LocalTensor<T> xLocal = inputQueueX.DeQue<T>();
            SmxToFloat(fpLocal, xLocal, rows * rowStride);
            PipeBarrier<PIPE_V>();
            for (int64_t row = 0; row < rows; ++row) {
                const int32_t rowOffsetElems = static_cast<int32_t>(row * rowStride);
                Sub(fpLocal[rowOffsetElems], fpLocal[rowOffsetElems], maxVec, laneCount);
                PipeBarrier<PIPE_V>();
                Exp(fpLocal[rowOffsetElems], fpLocal[rowOffsetElems], laneCount);
                PipeBarrier<PIPE_V>();
                Add(sumVec, sumVec, fpLocal[rowOffsetElems], laneCount);
                PipeBarrier<PIPE_V>();
            }
            inputQueueX.FreeTensor(xLocal);
        }

        // 第三遍：逐行 y = exp(x - max) / sum
        for (int64_t rowOffset = 0; rowOffset < axisSize_; rowOffset += chunkRows_) {
            int64_t rows = axisSize_ - rowOffset;
            if (rows > chunkRows_) {
                rows = chunkRows_;
            }
            CopyInRows(gmBase, laneOffset, rowOffset, rows, laneWidth, rowStride, contiguous);
            LocalTensor<T> xLocal = inputQueueX.DeQue<T>();
            SmxToFloat(fpLocal, xLocal, rows * rowStride);
            PipeBarrier<PIPE_V>();
            for (int64_t row = 0; row < rows; ++row) {
                const int32_t rowOffsetElems = static_cast<int32_t>(row * rowStride);
                Sub(fpLocal[rowOffsetElems], fpLocal[rowOffsetElems], maxVec, laneCount);
                PipeBarrier<PIPE_V>();
                Exp(fpLocal[rowOffsetElems], fpLocal[rowOffsetElems], laneCount);
                PipeBarrier<PIPE_V>();
                Div(fpLocal[rowOffsetElems], fpLocal[rowOffsetElems], sumVec, laneCount);
                PipeBarrier<PIPE_V>();
            }
            inputQueueX.FreeTensor(xLocal);
            CopyOutRows(gmBase, laneOffset, rowOffset, rows, laneWidth, rowStride);
        }
    }
}

template <typename T>
__aicore__ inline void Softmax<T>::Process()
{
    if (totalNum_ <= 0 || outerSize_ <= 0 || axisSize_ <= 0) {
        return;
    }
    for (int64_t outerIndex = startOuter_; outerIndex < endOuter_; ++outerIndex) {
        if (useRowPath_) {
            ProcessRow(outerIndex);
        } else {
            ProcessGeneral(outerIndex);
        }
    }
}

} // namespace NsSoftmax
#endif // SOFTMAX_H
