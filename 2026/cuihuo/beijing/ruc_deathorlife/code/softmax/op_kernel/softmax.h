/*!
 * \file softmax.h
 * \brief Softmax 算子 kernel 类定义
 *
 * 把输入按属性 dim 展平成 outer * reduce * inner：
 *   - inner == 1：reduce 维在最后，按整行（slice）计算；
 *   - inner  > 1：reduce 维不在最后，按 (outer, inner 列块) 计算。
 * 低精度输入统一 cast 到 float32 计算，最后再 cast 回原 dtype。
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
constexpr int64_t REDUCE_TMP_BYTES = 16384;
constexpr float FLT_MAX_VALUE = 3.4028234663852886e+38f;

template <typename T>
struct SoftmaxCastRound {
    static constexpr RoundMode value = RoundMode::CAST_NONE;
};
template <>
struct SoftmaxCastRound<bfloat16_t> {
    static constexpr RoundMode value = RoundMode::CAST_RINT;
};

template <typename T>
class Softmax {
public:
    __aicore__ inline Softmax(){};

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, const SoftmaxTilingData* tilingData);
    __aicore__ inline void Process();

private:
    __aicore__ inline void ProcessLastAxis();
    __aicore__ inline void ProcessNonLastAxis();

    // last-axis: 一行（一个 slice）一次搬入 UB 完成全部计算
    __aicore__ inline void LastAxisFullRow(int64_t rowBase);
    // last-axis: 行长超过 UB，三遍扫描（最大值 / 分母 / 归一化输出）
    __aicore__ inline void LastAxisStreamRow(int64_t rowBase);
    // last-axis 且 reduce == 2：成组搬入多行，用 Gather 取配对元素后向量化计算，
    // 避免逐行标量 ReduceMax/ReduceSum 的固定开销
    __aicore__ inline void LastAxisSmallR();
    // last-axis 且 reduce 较小：一次成组搬入 chunkRows 行，把标量同步摊薄到一组
    __aicore__ inline void LastAxisChunk();

    // non-last-axis: 一整列块（reduce * cols）全部驻留 UB，一次读一次写
    __aicore__ inline void NonLastFullItem(int64_t itemBase, int64_t cols);
    // non-last-axis: 列块无法驻留，在线两遍扫描
    __aicore__ inline void NonLastStreamItem(int64_t itemBase, int64_t cols);

    __aicore__ inline void LoadRow(int64_t gmOffset, int64_t cols, const LocalTensor<float>& dst);
    __aicore__ inline void StoreRow(int64_t gmOffset, int64_t cols, const LocalTensor<float>& src);
    // 成组搬入 rows 行：行间距 pitch 个元素，GM 相邻行间隔 gmStride 个元素
    __aicore__ inline LocalTensor<T> LoadRows(int64_t gmOffset, int64_t rows, int64_t cols, int64_t pitch,
                                              int64_t gmStride);
    __aicore__ inline void StoreRows(int64_t gmOffset, int64_t rows, int64_t cols, int64_t pitch, int64_t gmStride,
                                     const LocalTensor<T>& src);

private:
    TPipe pipe_;
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueue_;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outputQueue_;
    TBuf<TPosition::VECCALC> xCalcBuf_;
    TBuf<TPosition::VECCALC> xAllBuf_;
    TBuf<TPosition::VECCALC> maxBuf_;
    TBuf<TPosition::VECCALC> sumBuf_;
    TBuf<TPosition::VECCALC> maxNewBuf_;
    TBuf<TPosition::VECCALC> reduceTmpBuf_;
    TBuf<TPosition::VECCALC> xSmallBuf_;
    TBuf<TPosition::VECCALC> wSmallBuf_;
    TBuf<TPosition::VECCALC> mSmallBuf_;
    TBuf<TPosition::VECCALC> idxSwapBuf_;
    TBuf<TPosition::VECCALC> xTileBuf_;
    TBuf<TPosition::VECCALC> mTileBuf_;
    TBuf<TPosition::VECCALC> stBuf_;

    GlobalTensor<T> inputGM_;
    GlobalTensor<T> outputGM_;

    int64_t outer_ = 0;
    int64_t reduce_ = 0;
    int64_t inner_ = 0;
    int64_t rowsPerCore_ = 0;
    int64_t itemsPerCore_ = 0;
    int64_t innerBlock_ = 0;
    int64_t blocksPerOuter_ = 0;
    int64_t tileElems_ = 0;
    int64_t rowTile_ = 1;
    int64_t chunkRows_ = 0;
    int64_t chunkPitch_ = 0;
    bool lastAxis_ = false;
    bool fullLoad_ = false;
    bool smallR_ = false;
};

template <typename T>
__aicore__ inline void Softmax<T>::Init(GM_ADDR x, GM_ADDR y, const SoftmaxTilingData* tilingData)
{
    inputGM_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x));
    outputGM_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(y));

    outer_ = tilingData->outer;
    reduce_ = tilingData->reduce;
    inner_ = tilingData->inner;
    rowsPerCore_ = tilingData->rowsPerCore;
    itemsPerCore_ = tilingData->itemsPerCore;
    innerBlock_ = tilingData->innerBlock;
    blocksPerOuter_ = tilingData->blocksPerOuter;
    tileElems_ = tilingData->tileElems;
    rowTile_ = (tilingData->rowTile > 0) ? tilingData->rowTile : 1;
    chunkRows_ = (tilingData->chunkRows > 0) ? tilingData->chunkRows : 0;
    chunkPitch_ = (tilingData->chunkPitch > 0) ? tilingData->chunkPitch : 0;
    lastAxis_ = (tilingData->lastAxis != 0);
    fullLoad_ = (tilingData->fullLoad != 0);
    smallR_ = (tilingData->smallR != 0);

    if (outer_ <= 0 || reduce_ <= 0 || inner_ <= 0) {
        return;
    }

    if (smallR_) {
        // 成组路径：tileElems 为每次处理的行数
        const int64_t ntMax = tileElems_ * reduce_;
        const uint32_t inBytes = static_cast<uint32_t>(ntMax * sizeof(T));
        const uint32_t fBytes = static_cast<uint32_t>(ntMax * sizeof(float));
        pipe_.InitBuffer(inputQueue_, BUFFER_NUM, inBytes);
        pipe_.InitBuffer(outputQueue_, BUFFER_NUM, inBytes);
        pipe_.InitBuffer(xSmallBuf_, fBytes);
        pipe_.InitBuffer(wSmallBuf_, fBytes);
        pipe_.InitBuffer(mSmallBuf_, fBytes);
        pipe_.InitBuffer(idxSwapBuf_, static_cast<uint32_t>(ntMax * sizeof(uint32_t)));
    } else if (lastAxis_) {
        if (chunkRows_ > 0) {
            const uint32_t stageBytes = static_cast<uint32_t>(chunkRows_ * chunkPitch_ * sizeof(T));
            const uint32_t calcBytes = static_cast<uint32_t>(chunkRows_ * chunkPitch_ * sizeof(float));
            pipe_.InitBuffer(inputQueue_, BUFFER_NUM, stageBytes);
            pipe_.InitBuffer(outputQueue_, BUFFER_NUM, stageBytes);
            pipe_.InitBuffer(xCalcBuf_, calcBytes);
            pipe_.InitBuffer(maxBuf_, 512);
            pipe_.InitBuffer(sumBuf_, 512);
            pipe_.InitBuffer(reduceTmpBuf_, static_cast<uint32_t>(REDUCE_TMP_BYTES));
        } else {
            int64_t cap = (reduce_ <= tileElems_) ? reduce_ : tileElems_;
            pipe_.InitBuffer(inputQueue_, BUFFER_NUM, static_cast<uint32_t>(cap * sizeof(T)));
            pipe_.InitBuffer(outputQueue_, BUFFER_NUM, static_cast<uint32_t>(cap * sizeof(T)));
            pipe_.InitBuffer(xCalcBuf_, static_cast<uint32_t>(cap * sizeof(float)));
            pipe_.InitBuffer(maxBuf_, 256);
            pipe_.InitBuffer(sumBuf_, 256);
            pipe_.InitBuffer(reduceTmpBuf_, static_cast<uint32_t>(REDUCE_TMP_BYTES));
        }
    } else {
        const uint32_t stageBytes = static_cast<uint32_t>(rowTile_ * innerBlock_ * sizeof(T));
        pipe_.InitBuffer(inputQueue_, BUFFER_NUM, stageBytes);
        pipe_.InitBuffer(outputQueue_, BUFFER_NUM, stageBytes);
        if (fullLoad_) {
            pipe_.InitBuffer(xAllBuf_, static_cast<uint32_t>(reduce_ * innerBlock_ * sizeof(float)));
        } else {
            // 流式路径：一次成组驻留 rowTile_ 行 float 数据 + 5 组列向量
            pipe_.InitBuffer(xTileBuf_, static_cast<uint32_t>(rowTile_ * innerBlock_ * sizeof(float)));
            pipe_.InitBuffer(maxNewBuf_, static_cast<uint32_t>(innerBlock_ * sizeof(float)));
            pipe_.InitBuffer(mTileBuf_, static_cast<uint32_t>(innerBlock_ * sizeof(float)));
            pipe_.InitBuffer(stBuf_, static_cast<uint32_t>(innerBlock_ * sizeof(float)));
        }
        pipe_.InitBuffer(maxBuf_, static_cast<uint32_t>(innerBlock_ * sizeof(float)));
        pipe_.InitBuffer(sumBuf_, static_cast<uint32_t>(innerBlock_ * sizeof(float)));
    }
}

template <typename T>
__aicore__ inline void Softmax<T>::LoadRow(int64_t gmOffset, int64_t cols, const LocalTensor<float>& dst)
{
    LocalTensor<T> srcLocal = inputQueue_.template AllocTensor<T>();
    DataCopyExtParams copyParams(1, static_cast<uint32_t>(cols * sizeof(T)), 0, 0, 0);
    DataCopyPadExtParams<T> padParams;
    DataCopyPad(srcLocal, inputGM_[gmOffset], copyParams, padParams);
    inputQueue_.EnQue(srcLocal);

    srcLocal = inputQueue_.template DeQue<T>();
    if constexpr (IsSameType<T, float>::value) {
        Adds(dst, srcLocal, 0.0f, static_cast<int32_t>(cols));
    } else {
        Cast(dst, srcLocal, RoundMode::CAST_NONE, static_cast<int32_t>(cols));
    }
    inputQueue_.FreeTensor(srcLocal);
}

template <typename T>
__aicore__ inline void Softmax<T>::StoreRow(int64_t gmOffset, int64_t cols, const LocalTensor<float>& src)
{
    LocalTensor<T> dstLocal = outputQueue_.template AllocTensor<T>();
    if constexpr (IsSameType<T, float>::value) {
        Adds(dstLocal, src, 0.0f, static_cast<int32_t>(cols));
    } else {
        Cast(dstLocal, src, SoftmaxCastRound<T>::value, static_cast<int32_t>(cols));
    }
    outputQueue_.EnQue(dstLocal);

    dstLocal = outputQueue_.template DeQue<T>();
    DataCopyExtParams copyParams(1, static_cast<uint32_t>(cols * sizeof(T)), 0, 0, 0);
    DataCopyPad(outputGM_[gmOffset], dstLocal, copyParams);
    outputQueue_.FreeTensor(dstLocal);
}

template <typename T>
__aicore__ inline LocalTensor<T> Softmax<T>::LoadRows(int64_t gmOffset, int64_t rows, int64_t cols, int64_t pitch,
                                                      int64_t gmStride)
{
    LocalTensor<T> tile = inputQueue_.template AllocTensor<T>();
    const uint32_t blockBytes = static_cast<uint32_t>(cols * sizeof(T));
    const uint32_t paddedBytes = (blockBytes + 31U) & ~31U;  // DataCopyPad 目的端按 32B 补齐
    const uint32_t dstGap = (static_cast<uint32_t>(pitch * sizeof(T)) - paddedBytes) / 32U;
    DataCopyExtParams copyParams(static_cast<uint16_t>(rows), blockBytes,
                                 static_cast<uint32_t>((gmStride - cols) * sizeof(T)), dstGap, 0);
    DataCopyPadExtParams<T> padParams;
    if (paddedBytes > blockBytes) {
        padParams.isPad = true;
        padParams.rightPadding = static_cast<uint8_t>((paddedBytes - blockBytes) / sizeof(T));
        padParams.paddingValue = static_cast<T>(0);
    }
    DataCopyPad(tile, inputGM_[gmOffset], copyParams, padParams);
    inputQueue_.EnQue(tile);
    return inputQueue_.template DeQue<T>();
}

template <typename T>
__aicore__ inline void Softmax<T>::StoreRows(int64_t gmOffset, int64_t rows, int64_t cols, int64_t pitch,
                                             int64_t gmStride, const LocalTensor<T>& src)
{
    const uint32_t blockBytes = static_cast<uint32_t>(cols * sizeof(T));
    const uint32_t paddedBytes = (blockBytes + 31U) & ~31U;
    const uint32_t srcGap = (static_cast<uint32_t>(pitch * sizeof(T)) - paddedBytes) / 32U;
    DataCopyExtParams copyParams(static_cast<uint16_t>(rows), blockBytes, srcGap,
                                 static_cast<uint32_t>((gmStride - cols) * sizeof(T)), 0);
    DataCopyPad(outputGM_[gmOffset], src, copyParams);
}

template <typename T>
__aicore__ inline void Softmax<T>::LastAxisFullRow(int64_t rowBase)
{
    const int64_t r = reduce_;
    LocalTensor<float> x = xCalcBuf_.Get<float>();
    LocalTensor<float> maxLocal = maxBuf_.Get<float>();
    LocalTensor<float> sumLocal = sumBuf_.Get<float>();
    LocalTensor<float> tmp = reduceTmpBuf_.Get<float>();

    LoadRow(rowBase, r, x);

    ReduceMax(maxLocal, x, tmp, static_cast<int32_t>(r), false);
    SetFlag<HardEvent::V_S>(EVENT_ID0);
    WaitFlag<HardEvent::V_S>(EVENT_ID0);
    const float maxValue = maxLocal.GetValue(0);

    Adds(x, x, -maxValue, static_cast<int32_t>(r));
    Exp(x, x, static_cast<int32_t>(r));

    ReduceSum(sumLocal, x, tmp, static_cast<int32_t>(r));
    SetFlag<HardEvent::V_S>(EVENT_ID0);
    WaitFlag<HardEvent::V_S>(EVENT_ID0);
    const float invSum = 1.0f / sumLocal.GetValue(0);

    Muls(x, x, invSum, static_cast<int32_t>(r));
    StoreRow(rowBase, r, x);
}

template <typename T>
__aicore__ inline void Softmax<T>::LastAxisChunk()
{
    const int64_t blockIdx = GetBlockIdx();
    int64_t rowBegin = blockIdx * rowsPerCore_;
    if (rowBegin >= outer_) {
        return;
    }
    int64_t rowEnd = rowBegin + rowsPerCore_;
    if (rowEnd > outer_) {
        rowEnd = outer_;
    }

    const int64_t pitch = chunkPitch_;
    const int64_t G = chunkRows_;
    const int64_t r = reduce_;
    const int32_t n = static_cast<int32_t>(r);
    LocalTensor<float> xT = xCalcBuf_.Get<float>();
    LocalTensor<float> maxLocal = maxBuf_.Get<float>();
    LocalTensor<float> sumLocal = sumBuf_.Get<float>();
    LocalTensor<float> tmp = reduceTmpBuf_.Get<float>();

    for (int64_t base = rowBegin; base < rowEnd; base += G) {
        const int64_t rows = ((base + G) <= rowEnd) ? G : (rowEnd - base);
        const int32_t tileElems = static_cast<int32_t>(rows * pitch);

        // 一次成组搬入 rows 行（行间距 pitch），再整体 cast 到 float
        LocalTensor<T> inTile = LoadRows(base * r, rows, r, pitch, r);
        if constexpr (IsSameType<T, float>::value) {
            Adds(xT, inTile, 0.0f, tileElems);
        } else {
            Cast(xT, inTile, RoundMode::CAST_NONE, tileElems);
        }
        inputQueue_.FreeTensor(inTile);

        // 每行最大值（一组只做一次 V_S 同步）
        for (int64_t i = 0; i < rows; ++i) {
            ReduceMax(maxLocal[static_cast<int32_t>(i * 8)], xT[static_cast<int32_t>(i * pitch)], tmp, n, false);
        }
        SetFlag<HardEvent::V_S>(EVENT_ID0);
        WaitFlag<HardEvent::V_S>(EVENT_ID0);
        for (int64_t i = 0; i < rows; ++i) {
            const float maxValue = maxLocal.GetValue(static_cast<int32_t>(i * 8));
            LocalTensor<float> row = xT[static_cast<int32_t>(i * pitch)];
            Adds(row, row, -maxValue, n);
            Exp(row, row, n);
        }

        // 每行分母（同样只做一次 V_S 同步）
        for (int64_t i = 0; i < rows; ++i) {
            ReduceSum(sumLocal[static_cast<int32_t>(i * 8)], xT[static_cast<int32_t>(i * pitch)], tmp, n);
        }
        SetFlag<HardEvent::V_S>(EVENT_ID0);
        WaitFlag<HardEvent::V_S>(EVENT_ID0);
        for (int64_t i = 0; i < rows; ++i) {
            const float invSum = 1.0f / sumLocal.GetValue(static_cast<int32_t>(i * 8));
            LocalTensor<float> row = xT[static_cast<int32_t>(i * pitch)];
            Muls(row, row, invSum, n);
        }

        LocalTensor<T> outTile = outputQueue_.template AllocTensor<T>();
        if constexpr (IsSameType<T, float>::value) {
            Adds(outTile, xT, 0.0f, tileElems);
        } else {
            Cast(outTile, xT, SoftmaxCastRound<T>::value, tileElems);
        }
        outputQueue_.EnQue(outTile);
        outTile = outputQueue_.template DeQue<T>();
        StoreRows(base * r, rows, r, pitch, r, outTile);
        outputQueue_.FreeTensor(outTile);
    }
}

template <typename T>
__aicore__ inline void Softmax<T>::LastAxisStreamRow(int64_t rowBase)
{
    LocalTensor<float> x = xCalcBuf_.Get<float>();
    LocalTensor<float> maxLocal = maxBuf_.Get<float>();
    LocalTensor<float> sumLocal = sumBuf_.Get<float>();
    LocalTensor<float> tmp = reduceTmpBuf_.Get<float>();

    // 第一遍：整行最大值
    float maxValue = -FLT_MAX_VALUE;
    for (int64_t offset = 0; offset < reduce_; offset += tileElems_) {
        const int64_t count = (offset + tileElems_ <= reduce_) ? tileElems_ : (reduce_ - offset);
        LoadRow(rowBase + offset, count, x);
        ReduceMax(maxLocal, x, tmp, static_cast<int32_t>(count), false);
        SetFlag<HardEvent::V_S>(EVENT_ID0);
        WaitFlag<HardEvent::V_S>(EVENT_ID0);
        const float tileMax = maxLocal.GetValue(0);
        if (tileMax > maxValue) {
            maxValue = tileMax;
        }
    }

    // 第二遍：分母
    float sumValue = 0.0f;
    for (int64_t offset = 0; offset < reduce_; offset += tileElems_) {
        const int64_t count = (offset + tileElems_ <= reduce_) ? tileElems_ : (reduce_ - offset);
        LoadRow(rowBase + offset, count, x);
        Adds(x, x, -maxValue, static_cast<int32_t>(count));
        Exp(x, x, static_cast<int32_t>(count));
        ReduceSum(sumLocal, x, tmp, static_cast<int32_t>(count));
        SetFlag<HardEvent::V_S>(EVENT_ID0);
        WaitFlag<HardEvent::V_S>(EVENT_ID0);
        sumValue += sumLocal.GetValue(0);
    }

    const float invSum = 1.0f / sumValue;

    // 第三遍：归一化并写回
    for (int64_t offset = 0; offset < reduce_; offset += tileElems_) {
        const int64_t count = (offset + tileElems_ <= reduce_) ? tileElems_ : (reduce_ - offset);
        LoadRow(rowBase + offset, count, x);
        Adds(x, x, -maxValue, static_cast<int32_t>(count));
        Exp(x, x, static_cast<int32_t>(count));
        Muls(x, x, invSum, static_cast<int32_t>(count));
        StoreRow(rowBase + offset, count, x);
    }
}

template <typename T>
__aicore__ inline void Softmax<T>::LastAxisSmallR()
{
    const int64_t blockIdx = GetBlockIdx();
    int64_t rowBegin = blockIdx * rowsPerCore_;
    if (rowBegin >= outer_) {
        return;
    }
    int64_t rowEnd = rowBegin + rowsPerCore_;
    if (rowEnd > outer_) {
        rowEnd = outer_;
    }

    const int64_t ntMax = tileElems_ * reduce_;
    LocalTensor<float> xT = xSmallBuf_.Get<float>();
    LocalTensor<float> wT = wSmallBuf_.Get<float>();
    LocalTensor<float> mT = mSmallBuf_.Get<float>();
    LocalTensor<uint32_t> idxT = idxSwapBuf_.Get<uint32_t>();

    // Gather 的偏移单位是字节：idx[i] = (i ^ 1) * sizeof(float)，即取相邻元素（配对元素）。
    // 注意这里 gather 的源是 cast 后的 float32 张量，所以步长用 sizeof(float)。
    // reduce == 2，因此每一对就是一个 slice，i ^ 1 恰为同一 slice 里的另一个元素。
    const uint32_t esize = static_cast<uint32_t>(sizeof(float));
    for (int64_t i = 0; i < ntMax; ++i) {
        idxT.SetValue(i, static_cast<uint32_t>(i ^ 1) * esize);
    }
    SetFlag<HardEvent::S_V>(EVENT_ID0);
    WaitFlag<HardEvent::S_V>(EVENT_ID0);

    for (int64_t base = rowBegin; base < rowEnd; base += tileElems_) {
        int64_t rows = rowEnd - base;
        if (rows > tileElems_) {
            rows = tileElems_;
        }
        const int64_t n = rows * reduce_;
        const int32_t n32 = static_cast<int32_t>(n);

        LocalTensor<T> inLocal = inputQueue_.template AllocTensor<T>();
        DataCopyExtParams copyIn(1, static_cast<uint32_t>(n * sizeof(T)), 0, 0, 0);
        DataCopyPadExtParams<T> padIn;
        DataCopyPad(inLocal, inputGM_[base * reduce_], copyIn, padIn);
        inputQueue_.EnQue(inLocal);
        inLocal = inputQueue_.template DeQue<T>();
        if constexpr (IsSameType<T, float>::value) {
            Adds(xT, inLocal, 0.0f, n32);
        } else {
            Cast(xT, inLocal, RoundMode::CAST_NONE, n32);
        }
        inputQueue_.FreeTensor(inLocal);

        // w = 配对元素；m = max(x, w)；y = exp(x - m) / (exp(x - m) + exp(w - m))
        // 与 exp(x - m) / sum(exp(..)) 数学等价，且同样能正确处理 NaN/±inf。
        Gather(wT, xT, idxT, static_cast<uint32_t>(0), static_cast<uint32_t>(n));
        Max(mT, xT, wT, n32);
        Sub(xT, xT, mT, n32);
        Exp(xT, xT, n32);
        Sub(wT, wT, mT, n32);
        Exp(wT, wT, n32);
        Add(wT, wT, xT, n32);
        Div(xT, xT, wT, n32);

        LocalTensor<T> outLocal = outputQueue_.template AllocTensor<T>();
        if constexpr (IsSameType<T, float>::value) {
            Adds(outLocal, xT, 0.0f, n32);
        } else {
            Cast(outLocal, xT, SoftmaxCastRound<T>::value, n32);
        }
        outputQueue_.EnQue(outLocal);
        outLocal = outputQueue_.template DeQue<T>();
        DataCopyExtParams copyOut(1, static_cast<uint32_t>(n * sizeof(T)), 0, 0, 0);
        DataCopyPad(outputGM_[base * reduce_], outLocal, copyOut);
        outputQueue_.FreeTensor(outLocal);
    }
}

template <typename T>
__aicore__ inline void Softmax<T>::NonLastFullItem(int64_t itemBase, int64_t cols)
{
    LocalTensor<float> xAll = xAllBuf_.Get<float>();
    LocalTensor<float> maxLocal = maxBuf_.Get<float>();
    LocalTensor<float> sumLocal = sumBuf_.Get<float>();
    const int64_t pitch = innerBlock_;
    const int32_t n = static_cast<int32_t>(cols);

    // 成组搬入整个 item（一次 DataCopyPad 搬 rowTile_ 行），逐行 cast 到 float
    for (int64_t rowBase = 0; rowBase < reduce_; rowBase += rowTile_) {
        const int64_t rows = ((rowBase + rowTile_) <= reduce_) ? rowTile_ : (reduce_ - rowBase);
        LocalTensor<T> tile = LoadRows(itemBase + rowBase * inner_, rows, cols, innerBlock_, inner_);
        for (int64_t r = 0; r < rows; ++r) {
            LocalTensor<T> src = tile[static_cast<int32_t>(r * pitch)];
            LocalTensor<float> row = xAll[static_cast<int32_t>((rowBase + r) * pitch)];
            if constexpr (IsSameType<T, float>::value) {
                Adds(row, src, 0.0f, n);
            } else {
                Cast(row, src, RoundMode::CAST_NONE, n);
            }
        }
        inputQueue_.FreeTensor(tile);
    }

    Duplicate(maxLocal, -FLT_MAX_VALUE, n);
    for (int64_t r = 0; r < reduce_; ++r) {
        LocalTensor<float> row = xAll[static_cast<int32_t>(r * pitch)];
        Max(maxLocal, maxLocal, row, n);
    }

    Duplicate(sumLocal, 0.0f, n);
    for (int64_t r = 0; r < reduce_; ++r) {
        LocalTensor<float> row = xAll[static_cast<int32_t>(r * pitch)];
        Sub(row, row, maxLocal, n);
        Exp(row, row, n);
        Add(sumLocal, sumLocal, row, n);
    }

    // maxLocal 已完成使命，复用为 1/sum
    Duplicate(maxLocal, 1.0f, n);
    Div(maxLocal, maxLocal, sumLocal, n);

    // 成组写回
    for (int64_t rowBase = 0; rowBase < reduce_; rowBase += rowTile_) {
        const int64_t rows = ((rowBase + rowTile_) <= reduce_) ? rowTile_ : (reduce_ - rowBase);
        LocalTensor<T> outTile = outputQueue_.template AllocTensor<T>();
        for (int64_t r = 0; r < rows; ++r) {
            LocalTensor<float> row = xAll[static_cast<int32_t>((rowBase + r) * pitch)];
            Mul(row, row, maxLocal, n);
            LocalTensor<T> dst = outTile[static_cast<int32_t>(r * pitch)];
            if constexpr (IsSameType<T, float>::value) {
                Adds(dst, row, 0.0f, n);
            } else {
                Cast(dst, row, SoftmaxCastRound<T>::value, n);
            }
        }
        outputQueue_.EnQue(outTile);
        outTile = outputQueue_.template DeQue<T>();
        StoreRows(itemBase + rowBase * inner_, rows, cols, innerBlock_, inner_, outTile);
        outputQueue_.FreeTensor(outTile);
    }
}

template <typename T>
__aicore__ inline void Softmax<T>::NonLastStreamItem(int64_t itemBase, int64_t cols)
{
    LocalTensor<float> xTile = xTileBuf_.Get<float>();
    LocalTensor<float> maxLocal = maxBuf_.Get<float>();  // 运行最大值 M
    LocalTensor<float> sumLocal = sumBuf_.Get<float>();  // 运行分母 S
    LocalTensor<float> mNew = maxNewBuf_.Get<float>();   // 合并临时 / 1/S
    LocalTensor<float> mTile = mTileBuf_.Get<float>();   // 块内列最大值
    LocalTensor<float> st = stBuf_.Get<float>();         // 块内相对分母
    const int32_t n = static_cast<int32_t>(cols);
    const int64_t pitch = innerBlock_;

    Duplicate(maxLocal, -FLT_MAX_VALUE, n);
    Duplicate(sumLocal, 0.0f, n);

    // 第一遍：按行块归约。每块整块 cast 一次，块内只做「列最大值 -> 相对指数和」，
    // 再把 (mTile, st) 与运行中的 (M, S) 合并一次，避免逐行在线更新的额外 exp。
    LocalTensor<float> mCur = maxLocal;
    for (int64_t rowBase = 0; rowBase < reduce_; rowBase += rowTile_) {
        const int64_t rows = ((rowBase + rowTile_) <= reduce_) ? rowTile_ : (reduce_ - rowBase);
        LocalTensor<T> tile = LoadRows(itemBase + rowBase * inner_, rows, cols, pitch, inner_);
        const int32_t tileN = static_cast<int32_t>(rows * pitch);
        if constexpr (IsSameType<T, float>::value) {
            Adds(xTile, tile, 0.0f, tileN);
        } else {
            Cast(xTile, tile, RoundMode::CAST_NONE, tileN);
        }
        inputQueue_.FreeTensor(tile);

        Duplicate(mTile, -FLT_MAX_VALUE, n);
        for (int64_t r = 0; r < rows; ++r) {
            Max(mTile, mTile, xTile[static_cast<int32_t>(r * pitch)], n);
        }
        Duplicate(st, 0.0f, n);
        for (int64_t r = 0; r < rows; ++r) {
            LocalTensor<float> row = xTile[static_cast<int32_t>(r * pitch)];
            Sub(row, row, mTile, n);
            Exp(row, row, n);
            Add(st, st, row, n);
        }
        // Mnew = max(M, mTile)；M 之后不再需要，原缓冲复用为 exp(M - Mnew)
        Max(mNew, mCur, mTile, n);
        Sub(mCur, mCur, mNew, n);
        Exp(mCur, mCur, n);
        Mul(sumLocal, sumLocal, mCur, n);
        Sub(mTile, mTile, mNew, n);
        Exp(mTile, mTile, n);
        Mul(st, st, mTile, n);
        Add(sumLocal, sumLocal, st, n);
        LocalTensor<float> swap = mCur;
        mCur = mNew;
        mNew = swap;
    }

    // mCur 为最终最大值，mNew 缓冲复用为 1/sum
    Duplicate(mNew, 1.0f, n);
    Div(mNew, mNew, sumLocal, n);
    LocalTensor<float> invSum = mNew;

    // 第二遍：成组重读输入、整块 cast/归一化/写回
    for (int64_t rowBase = 0; rowBase < reduce_; rowBase += rowTile_) {
        const int64_t rows = ((rowBase + rowTile_) <= reduce_) ? rowTile_ : (reduce_ - rowBase);
        LocalTensor<T> tile = LoadRows(itemBase + rowBase * inner_, rows, cols, pitch, inner_);
        LocalTensor<T> outTile = outputQueue_.template AllocTensor<T>();
        const int32_t tileN = static_cast<int32_t>(rows * pitch);
        if constexpr (IsSameType<T, float>::value) {
            Adds(xTile, tile, 0.0f, tileN);
        } else {
            Cast(xTile, tile, RoundMode::CAST_NONE, tileN);
        }
        inputQueue_.FreeTensor(tile);
        for (int64_t r = 0; r < rows; ++r) {
            LocalTensor<float> row = xTile[static_cast<int32_t>(r * pitch)];
            Sub(row, row, mCur, n);
            Exp(row, row, n);
            Mul(row, row, invSum, n);
        }
        if constexpr (IsSameType<T, float>::value) {
            Adds(outTile, xTile, 0.0f, tileN);
        } else {
            Cast(outTile, xTile, SoftmaxCastRound<T>::value, tileN);
        }
        outputQueue_.EnQue(outTile);
        outTile = outputQueue_.template DeQue<T>();
        StoreRows(itemBase + rowBase * inner_, rows, cols, pitch, inner_, outTile);
        outputQueue_.FreeTensor(outTile);
    }
}

template <typename T>
__aicore__ inline void Softmax<T>::ProcessLastAxis()
{
    const int64_t blockIdx = GetBlockIdx();
    int64_t rowBegin = blockIdx * rowsPerCore_;
    if (rowBegin >= outer_) {
        return;
    }
    int64_t rowEnd = rowBegin + rowsPerCore_;
    if (rowEnd > outer_) {
        rowEnd = outer_;
    }

    if (reduce_ <= tileElems_) {
        for (int64_t r = rowBegin; r < rowEnd; ++r) {
            LastAxisFullRow(r * reduce_);
        }
    } else {
        for (int64_t r = rowBegin; r < rowEnd; ++r) {
            LastAxisStreamRow(r * reduce_);
        }
    }
}

template <typename T>
__aicore__ inline void Softmax<T>::ProcessNonLastAxis()
{
    const int64_t blockIdx = GetBlockIdx();
    const int64_t totalItems = outer_ * blocksPerOuter_;
    int64_t itemBegin = blockIdx * itemsPerCore_;
    if (itemBegin >= totalItems) {
        return;
    }
    int64_t itemEnd = itemBegin + itemsPerCore_;
    if (itemEnd > totalItems) {
        itemEnd = totalItems;
    }

    for (int64_t item = itemBegin; item < itemEnd; ++item) {
        const int64_t outerIdx = item / blocksPerOuter_;
        const int64_t blockIdxInOuter = item - outerIdx * blocksPerOuter_;
        const int64_t colStart = blockIdxInOuter * innerBlock_;
        if (colStart >= inner_) {
            continue;
        }
        int64_t cols = inner_ - colStart;
        if (cols > innerBlock_) {
            cols = innerBlock_;
        }
        const int64_t itemBase = outerIdx * reduce_ * inner_ + colStart;

        if (fullLoad_) {
            NonLastFullItem(itemBase, cols);
        } else {
            NonLastStreamItem(itemBase, cols);
        }
    }
}

template <typename T>
__aicore__ inline void Softmax<T>::Process()
{
    if (outer_ <= 0 || reduce_ <= 0 || inner_ <= 0) {
        return;
    }
    if (lastAxis_) {
        if (smallR_) {
            LastAxisSmallR();
        } else if (chunkRows_ > 0) {
            LastAxisChunk();
        } else {
            ProcessLastAxis();
        }
    } else {
        ProcessNonLastAxis();
    }
}

} // namespace NsSoftmax
#endif // SOFTMAX_H
