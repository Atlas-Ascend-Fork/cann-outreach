/*!
 * \file softmax.h
 * \brief Softmax 算子 kernel 类定义
 *
 * 计算语义：稳定 Softmax
 *   y = exp(x - max(x)) / sum(exp(x - max(x)))
 * dim 轴分解为 outer x dimSize x inner：
 *   - inner == 1（末轴）：按行处理，行内一次载入 UB 后归约；行超长时分块三趟扫描
 *   - inner >  1（非末轴）：按 (outer, inner tile) 单元处理，三趟扫描 dim 轴
 * 中间计算统一在 float32 上完成，最后转回输入 dtype。
 */

#ifndef SOFTMAX_H
#define SOFTMAX_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "softmax_tiling_data.h"
#include "softmax_tiling_key.h"

namespace NsSoftmax {

using namespace AscendC;

constexpr float NEG_FLOAT_MAX = -3.402823466e38f;  // float 最小值，最大值归约初值
constexpr int64_t MIN_CHUNK_ELEMS = 256;
constexpr int64_t MAX_INNER_TILE = 1024;

// ---------------- 类型转换助手 ----------------
__aicore__ inline void ToFloat(const LocalTensor<float>& dst, const LocalTensor<float>& src, int32_t n)
{
    Adds(dst, src, 0.0f, n);
}

__aicore__ inline void ToFloat(const LocalTensor<float>& dst, const LocalTensor<half>& src, int32_t n)
{
    Cast(dst, src, RoundMode::CAST_NONE, static_cast<uint32_t>(n));
}

__aicore__ inline void ToFloat(const LocalTensor<float>& dst, const LocalTensor<bfloat16_t>& src, int32_t n)
{
    Cast(dst, src, RoundMode::CAST_NONE, static_cast<uint32_t>(n));
}

__aicore__ inline void FromFloat(const LocalTensor<float>& dst, const LocalTensor<float>& src, int32_t n)
{
    Adds(dst, src, 0.0f, n);
}

__aicore__ inline void FromFloat(const LocalTensor<half>& dst, const LocalTensor<float>& src, int32_t n)
{
    Cast(dst, src, RoundMode::CAST_RINT, static_cast<uint32_t>(n));
}

__aicore__ inline void FromFloat(const LocalTensor<bfloat16_t>& dst, const LocalTensor<float>& src, int32_t n)
{
    Cast(dst, src, RoundMode::CAST_RINT, static_cast<uint32_t>(n));
}

template <typename T>
class Softmax {
public:
    __aicore__ inline Softmax(){};

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, const SoftmaxTilingData* tilingData);
    __aicore__ inline void Process();

private:
    __aicore__ inline void SplitUnits(int64_t units, int64_t& begin, int64_t& count) const;
    __aicore__ inline void ProcessRow(int64_t row);
    __aicore__ inline void ProcessUnit(int64_t outerIdx, int64_t innerStart, int64_t len);
    __aicore__ inline void LoadToFloatBuf(const LocalTensor<float>& dst, int64_t gmOffset, int32_t n);
    __aicore__ inline void StoreFromFloatBuf(const LocalTensor<float>& src, int64_t gmOffset, int32_t n);
    __aicore__ inline void SyncVS();

private:
    TPipe pipe;
    TQue<QuePosition::VECIN, 1> inputQueueX;
    TQue<QuePosition::VECOUT, 1> outputQueueY;
    TBuf<TPosition::VECCALC> bufF;    // float 工作缓冲（chunk 个）
    TBuf<TPosition::VECCALC> bufTmp;  // 归约临时缓冲（chunk 个）
    TBuf<TPosition::VECCALC> bufRed;  // 归约结果（8 个 float，独立保证对齐）
    TBuf<TPosition::VECCALC> bufMax;  // 非末轴：逐列最大值
    TBuf<TPosition::VECCALC> bufSum;  // 非末轴：逐列指数和

    GlobalTensor<T> inputGMX;
    GlobalTensor<T> outputGMY;

    int64_t outer_ = 0;
    int64_t dimSize_ = 0;
    int64_t inner_ = 0;
    int64_t innerTile_ = MAX_INNER_TILE;
    int64_t chunk_ = MIN_CHUNK_ELEMS;
    int64_t blockNum_ = 1;
    int64_t blockIdx_ = 0;
};

template <typename T>
__aicore__ inline void Softmax<T>::Init(GM_ADDR x, GM_ADDR y, const SoftmaxTilingData* tilingData)
{
    outer_ = tilingData->outer;
    dimSize_ = tilingData->dimSize;
    inner_ = tilingData->inner;
    chunk_ = tilingData->lastDimChunk;
    if (chunk_ < MIN_CHUNK_ELEMS) {
        chunk_ = MIN_CHUNK_ELEMS;
    }
    innerTile_ = tilingData->innerTile > 0 ? tilingData->innerTile : MAX_INNER_TILE;
    if (innerTile_ > chunk_) {
        innerTile_ = chunk_;
    }
    blockNum_ = tilingData->usedBlocks > 0 ? tilingData->usedBlocks : 1;
    blockIdx_ = static_cast<int64_t>(GetBlockIdx());

    inputGMX.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x));
    outputGMY.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(y));

    pipe.InitBuffer(inputQueueX, 1, static_cast<uint32_t>(chunk_ * static_cast<int64_t>(sizeof(T))));
    pipe.InitBuffer(outputQueueY, 1, static_cast<uint32_t>(chunk_ * static_cast<int64_t>(sizeof(T))));
    pipe.InitBuffer(bufF, static_cast<uint32_t>(chunk_ * static_cast<int64_t>(sizeof(float))));
    pipe.InitBuffer(bufTmp, static_cast<uint32_t>(chunk_ * static_cast<int64_t>(sizeof(float))));
    pipe.InitBuffer(bufRed, 32U);
    pipe.InitBuffer(bufMax, static_cast<uint32_t>(innerTile_ * static_cast<int64_t>(sizeof(float))));
    pipe.InitBuffer(bufSum, static_cast<uint32_t>(innerTile_ * static_cast<int64_t>(sizeof(float))));
}

template <typename T>
__aicore__ inline void Softmax<T>::SyncVS()
{
    event_t eventId = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_S));
    SetFlag<HardEvent::V_S>(eventId);
    WaitFlag<HardEvent::V_S>(eventId);
}

template <typename T>
__aicore__ inline void Softmax<T>::SplitUnits(int64_t units, int64_t& begin, int64_t& count) const
{
    const int64_t base = units / blockNum_;
    const int64_t rem = units % blockNum_;
    count = base + (blockIdx_ < rem ? 1 : 0);
    begin = blockIdx_ * base + (blockIdx_ < rem ? blockIdx_ : rem);
}

template <typename T>
__aicore__ inline void Softmax<T>::LoadToFloatBuf(const LocalTensor<float>& dst, int64_t gmOffset, int32_t n)
{
    DataCopyExtParams copyParams;
    copyParams.blockCount = 1;
    copyParams.blockLen = static_cast<uint32_t>(n) * static_cast<uint32_t>(sizeof(T));
    copyParams.srcStride = 0;
    copyParams.dstStride = 0;
    copyParams.rsv = 0;
    DataCopyPadExtParams<T> padParams;

    LocalTensor<T> inLocal = inputQueueX.AllocTensor<T>();
    DataCopyPad(inLocal, inputGMX[static_cast<uint64_t>(gmOffset)], copyParams, padParams);
    inputQueueX.EnQue(inLocal);
    inLocal = inputQueueX.DeQue<T>();
    ToFloat(dst, inLocal, n);
    inputQueueX.FreeTensor(inLocal);
}

template <typename T>
__aicore__ inline void Softmax<T>::StoreFromFloatBuf(const LocalTensor<float>& src, int64_t gmOffset, int32_t n)
{
    DataCopyExtParams copyParams;
    copyParams.blockCount = 1;
    copyParams.blockLen = static_cast<uint32_t>(n) * static_cast<uint32_t>(sizeof(T));
    copyParams.srcStride = 0;
    copyParams.dstStride = 0;
    copyParams.rsv = 0;

    LocalTensor<T> outLocal = outputQueueY.AllocTensor<T>();
    FromFloat(outLocal, src, n);
    outputQueueY.EnQue(outLocal);
    outLocal = outputQueueY.DeQue<T>();
    DataCopyPad(outputGMY[static_cast<uint64_t>(gmOffset)], outLocal, copyParams);
    outputQueueY.FreeTensor(outLocal);
}

template <typename T>
__aicore__ inline void Softmax<T>::ProcessRow(int64_t row)
{
    const int64_t base = row * dimSize_;
    LocalTensor<float> f = bufF.Get<float>();
    LocalTensor<float> tmp = bufTmp.Get<float>();
    LocalTensor<float> red = bufRed.Get<float>();

    if (dimSize_ <= chunk_) {
        // 整行可一次载入：1 次读 + 1 次写
        const int32_t n = static_cast<int32_t>(dimSize_);
        LoadToFloatBuf(f, base, n);
        ReduceMax<float>(red, f, tmp, n);
        SyncVS();
        const float maxVal = red.GetValue(0);
        Adds(f, f, -maxVal, n);
        Exp(f, f, n);
        ReduceSum<float>(red, f, tmp, n);
        SyncVS();
        const float sumVal = red.GetValue(0);
        Muls(f, f, 1.0f / sumVal, n);
        StoreFromFloatBuf(f, base, n);
        return;
    }

    // 超长行：分块三趟扫描（最大值 / 指数和 / 归一化输出）
    float maxVal = NEG_FLOAT_MAX;
    for (int64_t off = 0; off < dimSize_; off += chunk_) {
        const int64_t left = dimSize_ - off;
        const int32_t n = static_cast<int32_t>(left < chunk_ ? left : chunk_);
        LoadToFloatBuf(f, base + off, n);
        ReduceMax<float>(red, f, tmp, n);
        SyncVS();
        const float chunkMax = red.GetValue(0);
        if (chunkMax > maxVal) {
            maxVal = chunkMax;
        }
    }

    float sumVal = 0.0f;
    for (int64_t off = 0; off < dimSize_; off += chunk_) {
        const int64_t left = dimSize_ - off;
        const int32_t n = static_cast<int32_t>(left < chunk_ ? left : chunk_);
        LoadToFloatBuf(f, base + off, n);
        Adds(f, f, -maxVal, n);
        Exp(f, f, n);
        ReduceSum<float>(red, f, tmp, n);
        SyncVS();
        sumVal += red.GetValue(0);
    }

    const float invSum = 1.0f / sumVal;
    for (int64_t off = 0; off < dimSize_; off += chunk_) {
        const int64_t left = dimSize_ - off;
        const int32_t n = static_cast<int32_t>(left < chunk_ ? left : chunk_);
        LoadToFloatBuf(f, base + off, n);
        Adds(f, f, -maxVal, n);
        Exp(f, f, n);
        Muls(f, f, invSum, n);
        StoreFromFloatBuf(f, base + off, n);
    }
}

template <typename T>
__aicore__ inline void Softmax<T>::ProcessUnit(int64_t outerIdx, int64_t innerStart, int64_t len)
{
    const int32_t n = static_cast<int32_t>(len);
    const int64_t sliceBase = outerIdx * dimSize_ * inner_ + innerStart;
    LocalTensor<float> f = bufF.Get<float>();
    LocalTensor<float> maxF = bufMax.Get<float>();
    LocalTensor<float> sumF = bufSum.Get<float>();

    // 第一趟：沿 dim 轴逐点最大值
    Duplicate(maxF, NEG_FLOAT_MAX, n);
    for (int64_t k = 0; k < dimSize_; ++k) {
        LoadToFloatBuf(f, sliceBase + k * inner_, n);
        Max(maxF, maxF, f, n);
    }

    // 第二趟：逐点指数和
    Duplicate(sumF, 0.0f, n);
    for (int64_t k = 0; k < dimSize_; ++k) {
        LoadToFloatBuf(f, sliceBase + k * inner_, n);
        Sub(f, f, maxF, n);
        Exp(f, f, n);
        Add(sumF, sumF, f, n);
    }

    // 第三趟：归一化并写回
    for (int64_t k = 0; k < dimSize_; ++k) {
        LoadToFloatBuf(f, sliceBase + k * inner_, n);
        Sub(f, f, maxF, n);
        Exp(f, f, n);
        Div(f, f, sumF, n);
        StoreFromFloatBuf(f, sliceBase + k * inner_, n);
    }
}

template <typename T>
__aicore__ inline void Softmax<T>::Process()
{
    if ((outer_ <= 0) || (dimSize_ <= 0) || (inner_ <= 0)) {
        return;
    }
    if (inner_ == 1) {
        int64_t begin = 0;
        int64_t count = 0;
        SplitUnits(outer_, begin, count);
        for (int64_t row = begin; row < begin + count; ++row) {
            ProcessRow(row);
        }
    } else {
        const int64_t tiles = (inner_ + innerTile_ - 1) / innerTile_;
        const int64_t units = outer_ * tiles;
        int64_t begin = 0;
        int64_t count = 0;
        SplitUnits(units, begin, count);
        for (int64_t unit = begin; unit < begin + count; ++unit) {
            const int64_t outerIdx = unit / tiles;
            const int64_t innerStart = (unit % tiles) * innerTile_;
            int64_t len = inner_ - innerStart;
            if (len > innerTile_) {
                len = innerTile_;
            }
            ProcessUnit(outerIdx, innerStart, len);
        }
    }
}

} // namespace NsSoftmax
#endif // SOFTMAX_H
