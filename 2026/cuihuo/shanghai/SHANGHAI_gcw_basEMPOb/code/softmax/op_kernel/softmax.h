/*!
 * \file softmax.h
 * \brief Softmax 算子 kernel 类定义
 *
 * 输入按 dim 归一化，归一化前先减去沿 dim 的最大值以保证数值稳定。
 * 实现把输入视为 [outer, reduce, inner] 三块：
 *   - inner == 1（dim 为末轴）：每个 softmax 切片在 GM 中连续，按行处理；
 *   - inner > 1（dim 为非末轴）：按 inner 分块，沿 reduce 逐行搬入 UB 计算。
 * 计算统一升到 float32，输出时再转回输入 dtype。
 */

#ifndef SOFTMAX_H
#define SOFTMAX_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "softmax_tiling_data.h"
#include "softmax_tiling_key.h"

namespace NsSoftmax {

using namespace AscendC;

// 比任何有限 float 都小的哨兵值：全为 -inf 的切片经 exp(x-max) 得到全 0，
// 再做 0/0 得到 NaN，与 torch 的 softmax 行为一致。
constexpr float SOFTMAX_NEG_BIG = -3.4028234663852886e+38f;

template <typename T>
class Softmax {
public:
    __aicore__ inline Softmax(){};

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, const SoftmaxTilingData* tilingData);
    __aicore__ inline void Process();

private:
    __aicore__ inline void ProcessLastDim(int64_t row);
    __aicore__ inline void ProcessTile(int64_t outerIdx, int64_t tileIdx);
    __aicore__ inline void LoadFloatRow(const LocalTensor<float>& dst, const LocalTensor<T>& src, int32_t count);
    __aicore__ inline void StoreFloatRow(const LocalTensor<T>& dst, const LocalTensor<float>& src, int32_t count);
    __aicore__ inline void SyncScalar();

private:
    TPipe pipe;
    TQue<QuePosition::VECIN, 1> inputQueueX;
    TQue<QuePosition::VECOUT, 1> outputQueueY;
    TBuf<TPosition::VECCALC> rowFBuf;
    TBuf<TPosition::VECCALC> auxBufA;
    TBuf<TPosition::VECCALC> auxBufB;
    TBuf<TPosition::VECCALC> scalarBuf;

    GlobalTensor<T> inputGMX;
    GlobalTensor<T> outputGMY;

    int64_t totalNum_ = 0;
    int64_t reduce_ = 1;
    int64_t inner_ = 1;
    int64_t reduceTile_ = 1;
    int64_t innerTile_ = 1;
    int64_t numInnerTiles_ = 1;
    int64_t numUnits_ = 0;
    int64_t unitsPerCore_ = 1;
    bool lastDim_ = true;
};

template <typename T>
__aicore__ inline void Softmax<T>::Init(GM_ADDR x, GM_ADDR y, const SoftmaxTilingData* tilingData)
{
    totalNum_ = tilingData->totalNum;
    reduce_ = tilingData->reduce > 0 ? tilingData->reduce : 1;
    inner_ = tilingData->inner > 0 ? tilingData->inner : 1;
    reduceTile_ = tilingData->reduceTile > 0 ? tilingData->reduceTile : 1;
    innerTile_ = tilingData->innerTile > 0 ? tilingData->innerTile : 1;
    numInnerTiles_ = tilingData->numInnerTiles > 0 ? tilingData->numInnerTiles : 1;
    numUnits_ = tilingData->numUnits;
    unitsPerCore_ = tilingData->unitsPerCore > 0 ? tilingData->unitsPerCore : 1;
    lastDim_ = (tilingData->lastDim != 0);

    inputGMX.SetGlobalBuffer((__gm__ T*)x, totalNum_);
    outputGMY.SetGlobalBuffer((__gm__ T*)y, totalNum_);

    int64_t tile = lastDim_ ? reduceTile_ : innerTile_;
    int64_t vecBytes = ((tile * 4 + 31) / 32) * 32;
    int64_t dataBytes = ((tile * static_cast<int64_t>(sizeof(T)) + 31) / 32) * 32;
    pipe.InitBuffer(inputQueueX, 1, dataBytes);
    pipe.InitBuffer(outputQueueY, 1, dataBytes);
    pipe.InitBuffer(rowFBuf, vecBytes);
    pipe.InitBuffer(auxBufA, vecBytes);
    pipe.InitBuffer(auxBufB, vecBytes);
    pipe.InitBuffer(scalarBuf, 32);
}

template <typename T>
__aicore__ inline void Softmax<T>::LoadFloatRow(
    const LocalTensor<float>& dst, const LocalTensor<T>& src, int32_t count)
{
    if constexpr (sizeof(T) == sizeof(float)) {
        Adds(dst, src.template ReinterpretCast<float>(), 0.0f, count);
    } else {
        Cast(dst, src, RoundMode::CAST_NONE, count);
    }
}

template <typename T>
__aicore__ inline void Softmax<T>::StoreFloatRow(
    const LocalTensor<T>& dst, const LocalTensor<float>& src, int32_t count)
{
    if constexpr (sizeof(T) == sizeof(float)) {
        Adds(dst.template ReinterpretCast<float>(), src, 0.0f, count);
    } else {
        Cast(dst, src, RoundMode::CAST_RINT, count);
    }
}

template <typename T>
__aicore__ inline void Softmax<T>::SyncScalar()
{
    event_t eventId = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_S));
    SetFlag<HardEvent::V_S>(eventId);
    WaitFlag<HardEvent::V_S>(eventId);
}

// dim 为末轴：每行 reduce_ 个连续元素做一次 softmax，reduce 方向可分块。
template <typename T>
__aicore__ inline void Softmax<T>::ProcessLastDim(int64_t row)
{
    const int64_t base = row * reduce_;
    const int64_t tile = reduceTile_;
    LocalTensor<float> rowF = rowFBuf.Get<float>();
    LocalTensor<float> work = auxBufA.Get<float>();
    LocalTensor<float> scalar = scalarBuf.Get<float>();

    // 第一遍：沿 reduce 求最大值
    float maxVal = SOFTMAX_NEG_BIG;
    for (int64_t off = 0; off < reduce_; off += tile) {
        int64_t cnt = reduce_ - off;
        if (cnt > tile) {
            cnt = tile;
        }
        LocalTensor<T> xLocal = inputQueueX.template AllocTensor<T>();
        DataCopyExtParams copyParams{1, static_cast<uint32_t>(cnt * sizeof(T)), 0, 0, 0};
        DataCopyPad(xLocal, inputGMX[base + off], copyParams, {false, 0, 0, static_cast<T>(0)});
        inputQueueX.EnQue(xLocal);
        xLocal = inputQueueX.template DeQue<T>();
        LoadFloatRow(rowF, xLocal, static_cast<int32_t>(cnt));
        inputQueueX.FreeTensor(xLocal);

        ReduceMax(scalar, rowF, work, static_cast<int32_t>(cnt));
        SyncScalar();
        float blockMax = scalar.GetValue(0);
        if (blockMax > maxVal) {
            maxVal = blockMax;
        }
    }

    // 第二遍：求 sum(exp(x - max))
    float sumVal = 0.0f;
    for (int64_t off = 0; off < reduce_; off += tile) {
        int64_t cnt = reduce_ - off;
        if (cnt > tile) {
            cnt = tile;
        }
        LocalTensor<T> xLocal = inputQueueX.template AllocTensor<T>();
        DataCopyExtParams copyParams{1, static_cast<uint32_t>(cnt * sizeof(T)), 0, 0, 0};
        DataCopyPad(xLocal, inputGMX[base + off], copyParams, {false, 0, 0, static_cast<T>(0)});
        inputQueueX.EnQue(xLocal);
        xLocal = inputQueueX.template DeQue<T>();
        LoadFloatRow(rowF, xLocal, static_cast<int32_t>(cnt));
        inputQueueX.FreeTensor(xLocal);

        Adds(rowF, rowF, -maxVal, static_cast<int32_t>(cnt));
        Exp(rowF, rowF, static_cast<int32_t>(cnt));
        ReduceSum(scalar, rowF, work, static_cast<int32_t>(cnt));
        SyncScalar();
        sumVal += scalar.GetValue(0);
    }

    // 第三遍：归一化并写回
    const float invSum = 1.0f / sumVal;
    for (int64_t off = 0; off < reduce_; off += tile) {
        int64_t cnt = reduce_ - off;
        if (cnt > tile) {
            cnt = tile;
        }
        LocalTensor<T> xLocal = inputQueueX.template AllocTensor<T>();
        DataCopyExtParams copyParams{1, static_cast<uint32_t>(cnt * sizeof(T)), 0, 0, 0};
        DataCopyPad(xLocal, inputGMX[base + off], copyParams, {false, 0, 0, static_cast<T>(0)});
        inputQueueX.EnQue(xLocal);
        xLocal = inputQueueX.template DeQue<T>();
        LoadFloatRow(rowF, xLocal, static_cast<int32_t>(cnt));
        inputQueueX.FreeTensor(xLocal);

        Adds(rowF, rowF, -maxVal, static_cast<int32_t>(cnt));
        Exp(rowF, rowF, static_cast<int32_t>(cnt));
        Muls(rowF, rowF, invSum, static_cast<int32_t>(cnt));

        LocalTensor<T> yLocal = outputQueueY.template AllocTensor<T>();
        StoreFloatRow(yLocal, rowF, static_cast<int32_t>(cnt));
        outputQueueY.EnQue(yLocal);
        yLocal = outputQueueY.template DeQue<T>();
        DataCopyPad(outputGMY[base + off], yLocal, copyParams);
        outputQueueY.FreeTensor(yLocal);
    }
}

// dim 为非末轴：固定 outer，沿 inner 分块，每块是一个 [reduce, cnt] 的二维切片。
template <typename T>
__aicore__ inline void Softmax<T>::ProcessTile(int64_t outerIdx, int64_t tileIdx)
{
    const int64_t j0 = tileIdx * innerTile_;
    int64_t cnt = inner_ - j0;
    if (cnt > innerTile_) {
        cnt = innerTile_;
    }
    const int64_t base = outerIdx * reduce_ * inner_ + j0;
    const int64_t rowStride = inner_;
    LocalTensor<float> rowF = rowFBuf.Get<float>();
    LocalTensor<float> maxBuf = auxBufA.Get<float>();
    LocalTensor<float> sumBuf = auxBufB.Get<float>();

    // 第一遍：逐行取 max
    Duplicate(maxBuf, SOFTMAX_NEG_BIG, static_cast<int32_t>(cnt));
    for (int64_t r = 0; r < reduce_; ++r) {
        LocalTensor<T> xLocal = inputQueueX.template AllocTensor<T>();
        DataCopyExtParams copyParams{1, static_cast<uint32_t>(cnt * sizeof(T)), 0, 0, 0};
        DataCopyPad(xLocal, inputGMX[base + r * rowStride], copyParams, {false, 0, 0, static_cast<T>(0)});
        inputQueueX.EnQue(xLocal);
        xLocal = inputQueueX.template DeQue<T>();
        LoadFloatRow(rowF, xLocal, static_cast<int32_t>(cnt));
        inputQueueX.FreeTensor(xLocal);
        Max(maxBuf, maxBuf, rowF, static_cast<int32_t>(cnt));
    }

    // 第二遍：sum(exp(x - max))
    Duplicate(sumBuf, 0.0f, static_cast<int32_t>(cnt));
    for (int64_t r = 0; r < reduce_; ++r) {
        LocalTensor<T> xLocal = inputQueueX.template AllocTensor<T>();
        DataCopyExtParams copyParams{1, static_cast<uint32_t>(cnt * sizeof(T)), 0, 0, 0};
        DataCopyPad(xLocal, inputGMX[base + r * rowStride], copyParams, {false, 0, 0, static_cast<T>(0)});
        inputQueueX.EnQue(xLocal);
        xLocal = inputQueueX.template DeQue<T>();
        LoadFloatRow(rowF, xLocal, static_cast<int32_t>(cnt));
        inputQueueX.FreeTensor(xLocal);
        Sub(rowF, rowF, maxBuf, static_cast<int32_t>(cnt));
        Exp(rowF, rowF, static_cast<int32_t>(cnt));
        Add(sumBuf, sumBuf, rowF, static_cast<int32_t>(cnt));
    }

    // 第三遍：逐行归一化并写回
    for (int64_t r = 0; r < reduce_; ++r) {
        LocalTensor<T> xLocal = inputQueueX.template AllocTensor<T>();
        DataCopyExtParams copyParams{1, static_cast<uint32_t>(cnt * sizeof(T)), 0, 0, 0};
        DataCopyPad(xLocal, inputGMX[base + r * rowStride], copyParams, {false, 0, 0, static_cast<T>(0)});
        inputQueueX.EnQue(xLocal);
        xLocal = inputQueueX.template DeQue<T>();
        LoadFloatRow(rowF, xLocal, static_cast<int32_t>(cnt));
        inputQueueX.FreeTensor(xLocal);
        Sub(rowF, rowF, maxBuf, static_cast<int32_t>(cnt));
        Exp(rowF, rowF, static_cast<int32_t>(cnt));
        Div(rowF, rowF, sumBuf, static_cast<int32_t>(cnt));

        LocalTensor<T> yLocal = outputQueueY.template AllocTensor<T>();
        StoreFloatRow(yLocal, rowF, static_cast<int32_t>(cnt));
        outputQueueY.EnQue(yLocal);
        yLocal = outputQueueY.template DeQue<T>();
        DataCopyPad(outputGMY[base + r * rowStride], yLocal, copyParams);
        outputQueueY.FreeTensor(yLocal);
    }
}

template <typename T>
__aicore__ inline void Softmax<T>::Process()
{
    if (numUnits_ <= 0) {
        return;
    }
    int64_t unit = static_cast<int64_t>(GetBlockIdx()) * unitsPerCore_;
    if (unit >= numUnits_) {
        return;
    }
    int64_t end = unit + unitsPerCore_;
    if (end > numUnits_) {
        end = numUnits_;
    }
    if (lastDim_) {
        for (int64_t u = unit; u < end; ++u) {
            ProcessLastDim(u);
        }
    } else {
        for (int64_t u = unit; u < end; ++u) {
            int64_t outerIdx = u / numInnerTiles_;
            int64_t tileIdx = u - outerIdx * numInnerTiles_;
            ProcessTile(outerIdx, tileIdx);
        }
    }
}

} // namespace NsSoftmax
#endif // SOFTMAX_H