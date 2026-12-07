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

template <typename T>
class Softmax {
public:
    __aicore__ inline Softmax(){};

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, const SoftmaxTilingData* tilingData);
    __aicore__ inline void Process();

private:
    __aicore__ inline void CopyIn(int64_t offset, int32_t count);
    __aicore__ inline void CopyOut(int64_t offset, int32_t count);
    __aicore__ inline float ReadReduction();
    __aicore__ inline void ComputeRow(int64_t offset);
    __aicore__ inline void ComputeColumns(int64_t offset, int32_t count);

private:
    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueueX;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outputQueueY;
    TBuf<QuePosition::VECCALC> values_;
    TBuf<QuePosition::VECCALC> reduceTmp_;
    TBuf<QuePosition::VECCALC> reduceResult_;
    TBuf<QuePosition::VECCALC> maxima_;
    TBuf<QuePosition::VECCALC> sums_;

    GlobalTensor<T> inputGMX;
    GlobalTensor<T> outputGMY;

    int64_t axisLength_ = 1;
    int64_t innerSize_ = 1;
    int64_t columnTiles_ = 0;
    int64_t firstUnit_ = 0;
    int64_t endUnit_ = 0;
    int32_t ubLength_ = 0;
};

template <typename T>
__aicore__ inline void Softmax<T>::Init(GM_ADDR x, GM_ADDR y, const SoftmaxTilingData* tilingData)
{
    const int64_t total = tilingData->totalNum;
    if (total == 0) {
        return;
    }
    axisLength_ = tilingData->axisLength;
    innerSize_ = tilingData->innerSize;
    ubLength_ = tilingData->ubFactor;
    columnTiles_ = (innerSize_ - 1) / ubLength_ + 1;
    const int64_t workUnits = total / axisLength_ / innerSize_ * columnTiles_;
    firstUnit_ = GetBlockIdx() * tilingData->blockFactor;
    const int64_t blockEnd = firstUnit_ + tilingData->blockFactor;
    endUnit_ = blockEnd < workUnits ? blockEnd : workUnits;

    inputGMX.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x), total);
    outputGMY.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(y), total);
#ifndef ASCENDC_CPU_DEBUG
    // 使用 Inf/NaN 模式，保留特殊值切片的结果。
    AscendCUtils::SetOverflow(1);
#endif
    pipe.InitBuffer(inputQueueX, BUFFER_NUM, ubLength_ * sizeof(T));
    pipe.InitBuffer(outputQueueY, BUFFER_NUM, ubLength_ * sizeof(T));
    pipe.InitBuffer(values_, ubLength_ * sizeof(float));
    if (innerSize_ == 1) {
        pipe.InitBuffer(reduceTmp_, ubLength_ * sizeof(float));
        pipe.InitBuffer(reduceResult_, kUbBlockBytes);
    } else {
        pipe.InitBuffer(maxima_, ubLength_ * sizeof(float));
        pipe.InitBuffer(sums_, ubLength_ * sizeof(float));
    }
}

template <typename T>
__aicore__ inline void Softmax<T>::CopyIn(int64_t offset, int32_t count)
{
    auto input = inputQueueX.AllocTensor<T>();
    const DataCopyExtParams copy{1, static_cast<uint32_t>(count * sizeof(T)), 0, 0, 0};
    const DataCopyPadExtParams<T> padding{};
    DataCopyPad(input, inputGMX[offset], copy, padding);
    inputQueueX.EnQue(input);
    input = inputQueueX.DeQue<T>();

    const auto values = values_.Get<float>();
    PipeBarrier<PIPE_V>();
    if constexpr (sizeof(T) == sizeof(float)) {
        Adds(values, input, 0.0F, count);
    } else {
        Cast(values, input, RoundMode::CAST_NONE, count);
    }
    inputQueueX.FreeTensor(input);
    PipeBarrier<PIPE_V>();
}

template <typename T>
__aicore__ inline void Softmax<T>::CopyOut(int64_t offset, int32_t count)
{
    auto output = outputQueueY.AllocTensor<T>();
    const auto values = values_.Get<float>();
    PipeBarrier<PIPE_V>();
    if constexpr (sizeof(T) == sizeof(float)) {
        Adds(output, values, 0.0F, count);
    } else {
        Cast(output, values, RoundMode::CAST_RINT, count);
    }
    outputQueueY.EnQue(output);
    output = outputQueueY.DeQue<T>();
    const DataCopyExtParams copy{1, static_cast<uint32_t>(count * sizeof(T)), 0, 0, 0};
    DataCopyPad(outputGMY[offset], output, copy);
    outputQueueY.FreeTensor(output);
}

template <typename T>
__aicore__ inline float Softmax<T>::ReadReduction()
{
    const auto readEvent = static_cast<event_t>(pipe.FetchEventID(HardEvent::V_S));
    SetFlag<HardEvent::V_S>(readEvent);
    WaitFlag<HardEvent::V_S>(readEvent);
    const float value = reduceResult_.Get<float>().GetValue(0);
    const auto writeEvent = static_cast<event_t>(pipe.FetchEventID(HardEvent::S_V));
    SetFlag<HardEvent::S_V>(writeEvent);
    WaitFlag<HardEvent::S_V>(writeEvent);
    return value;
}

template <typename T>
__aicore__ inline void Softmax<T>::ComputeRow(int64_t offset)
{
    const auto values = values_.Get<float>();
    const auto scratch = reduceTmp_.Get<float>();
    const auto result = reduceResult_.Get<float>();

    // 长行先跨 UB 分块求最大值及指数和，短行直接复用 UB 内的数据。
    float maximum = -__builtin_inff();
    for (int64_t pos = 0; pos < axisLength_; pos += ubLength_) {
        const int64_t remaining = axisLength_ - pos;
        const int32_t count = remaining < ubLength_ ? remaining : ubLength_;
        CopyIn(offset + pos, count);
        ReduceMax(result, values, scratch, count);
        const float tileMax = ReadReduction();
        if (tileMax > maximum) {
            maximum = tileMax;
        }
    }

    const bool fitsInUb = axisLength_ <= ubLength_;
    float sum = 0.0F;
    for (int64_t pos = 0; pos < axisLength_; pos += ubLength_) {
        const int64_t remaining = axisLength_ - pos;
        const int32_t count = remaining < ubLength_ ? remaining : ubLength_;
        if (!fitsInUb) {
            CopyIn(offset + pos, count);
        }
        Adds(values, values, -maximum, count);
        PipeBarrier<PIPE_V>();
        Exp(values, values, count);
        PipeBarrier<PIPE_V>();
        ReduceSum(result, values, scratch, count);
        sum += ReadReduction();
    }

    const float reciprocal = 1.0F / sum;
    for (int64_t pos = 0; pos < axisLength_; pos += ubLength_) {
        const int64_t remaining = axisLength_ - pos;
        const int32_t count = remaining < ubLength_ ? remaining : ubLength_;
        if (!fitsInUb) {
            CopyIn(offset + pos, count);
            Adds(values, values, -maximum, count);
            PipeBarrier<PIPE_V>();
            Exp(values, values, count);
            PipeBarrier<PIPE_V>();
        }
        Muls(values, values, reciprocal, count);
        CopyOut(offset + pos, count);
    }
}

template <typename T>
__aicore__ inline void Softmax<T>::ComputeColumns(int64_t offset, int32_t count)
{
    // 每个向量位置对应一列，沿归约轴分别累积最大值和指数和。
    const auto values = values_.Get<float>();
    const auto maxima = maxima_.Get<float>();
    const auto sums = sums_.Get<float>();
    const int64_t end = offset + axisLength_ * innerSize_;
    Duplicate(maxima, -__builtin_inff(), count);
    Duplicate(sums, 0.0F, count);
    for (int64_t pos = offset; pos < end; pos += innerSize_) {
        CopyIn(pos, count);
        Max(maxima, maxima, values, count);
    }
    for (int64_t pos = offset; pos < end; pos += innerSize_) {
        CopyIn(pos, count);
        Sub(values, values, maxima, count);
        PipeBarrier<PIPE_V>();
        Exp(values, values, count);
        PipeBarrier<PIPE_V>();
        Add(sums, sums, values, count);
    }
    for (int64_t pos = offset; pos < end; pos += innerSize_) {
        CopyIn(pos, count);
        Sub(values, values, maxima, count);
        PipeBarrier<PIPE_V>();
        Exp(values, values, count);
        PipeBarrier<PIPE_V>();
        Div(values, values, sums, count);
        CopyOut(pos, count);
    }
}

template <typename T>
__aicore__ inline void Softmax<T>::Process()
{
    for (int64_t unit = firstUnit_; unit < endUnit_; ++unit) {
        const int64_t outer = unit / columnTiles_;
        if (innerSize_ == 1) {
            ComputeRow(outer * axisLength_);
        } else {
            const int64_t column = (unit % columnTiles_) * ubLength_;
            const int64_t remaining = innerSize_ - column;
            const int32_t count = remaining < ubLength_ ? remaining : ubLength_;
            ComputeColumns(outer * axisLength_ * innerSize_ + column, count);
        }
    }
}

} // namespace NsSoftmax
#endif // SOFTMAX_H
