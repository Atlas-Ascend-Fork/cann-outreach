/*!
 * \file softmax.h
 * \brief Bounded-UB softmax for FP16, FP32 and BF16, along any valid axis.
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
    __aicore__ inline Softmax() {}
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, const SoftmaxTilingData* tilingData);
    __aicore__ inline void Process();

private:
    __aicore__ inline LocalTensor<float> LoadFloat(int64_t offset, int32_t count);
    __aicore__ inline void StoreFloat(int64_t offset, int32_t count, const LocalTensor<float>& values);
    __aicore__ inline float ReduceMaximum(const LocalTensor<float>& values, int32_t count);
    __aicore__ inline float ReduceTotal(const LocalTensor<float>& values, int32_t count);
    __aicore__ inline void Exponentiate(const LocalTensor<float>& values, float maximum, int32_t count);
    __aicore__ inline void ProcessRow(int64_t row);
    __aicore__ inline void ProcessLongRow(int64_t row);
    __aicore__ inline void ProcessInnerTile(int64_t task);
    __aicore__ inline void ProcessUnitAxis(int64_t task);
    __aicore__ inline void SyncVToS();
    __aicore__ inline void SyncSToV();
    __aicore__ inline int32_t TileCount(int64_t remaining) const
    {
        return static_cast<int32_t>(remaining < tileSize_ ? remaining : tileSize_);
    }

    TPipe pipe_;
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueue_;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outputQueue_;
    TBuf<TPosition::VECCALC> workBuf_;
    TBuf<TPosition::VECCALC> reduceBuf_;
    TBuf<TPosition::VECCALC> maxBuf_;
    TBuf<TPosition::VECCALC> sumBuf_;
    TBuf<TPosition::VECCALC> correctionBuf_;
    TBuf<TPosition::VECCALC> nextSumBuf_;
    GlobalTensor<T> input_;
    GlobalTensor<T> output_;

    int64_t total_ = 0;
    int64_t reduce_ = 0;
    int64_t inner_ = 0;
    int64_t tileSize_ = 0;
    int64_t innerTiles_ = 0;
    int64_t beginTask_ = 0;
    int64_t endTask_ = 0;
};

template <typename T>
__aicore__ inline void Softmax<T>::SyncVToS()
{
    const event_t event = static_cast<event_t>(pipe_.FetchEventID(HardEvent::V_S));
    SetFlag<HardEvent::V_S>(event);
    WaitFlag<HardEvent::V_S>(event);
}

template <typename T>
__aicore__ inline void Softmax<T>::SyncSToV()
{
    const event_t event = static_cast<event_t>(pipe_.FetchEventID(HardEvent::S_V));
    SetFlag<HardEvent::S_V>(event);
    WaitFlag<HardEvent::S_V>(event);
}

template <typename T>
__aicore__ inline void Softmax<T>::Init(GM_ADDR x, GM_ADDR y, const SoftmaxTilingData* data)
{
    total_ = data->totalNum;
    reduce_ = data->reduceNum;
    inner_ = data->innerNum;
    tileSize_ = data->ubFactor;
    if (total_ <= 0 || reduce_ <= 0 || inner_ <= 0 || tileSize_ <= 0 || data->blockFactor <= 0) {
        return;
    }

    int64_t taskCount;
    if (reduce_ == 1) {
        taskCount = (total_ - 1) / tileSize_ + 1;
    } else if (inner_ == 1) {
        taskCount = total_ / reduce_;
    } else {
        innerTiles_ = (inner_ - 1) / tileSize_ + 1;
        taskCount = (total_ / reduce_ / inner_) * innerTiles_;
    }
    const int64_t block = static_cast<int64_t>(GetBlockIdx());
    if (block >= (taskCount - 1) / data->blockFactor + 1) {
        return;
    }
    beginTask_ = block * data->blockFactor;
    const int64_t remaining = taskCount - beginTask_;
    endTask_ = beginTask_ + (remaining < data->blockFactor ? remaining : data->blockFactor);

    input_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x), total_);
    output_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(y), total_);

    // Host selects a multiple of 16 elements and budgets every buffer below.
    const uint32_t ioBytes = static_cast<uint32_t>(tileSize_ * sizeof(T));
    const uint32_t fp32Bytes = static_cast<uint32_t>(tileSize_ * sizeof(float));
    pipe_.InitBuffer(inputQueue_, BUFFER_NUM, ioBytes);
    pipe_.InitBuffer(outputQueue_, BUFFER_NUM, ioBytes);
    pipe_.InitBuffer(workBuf_, fp32Bytes);
    if (inner_ == 1 || reduce_ == 1) {
        // Result occupies the first 32 bytes; reduction workspace follows.
        // A full FP32 tile covers the Level-2 reduction scratch requirement
        // at this bounded tile size, with additional alignment space.
        pipe_.InitBuffer(reduceBuf_, fp32Bytes + static_cast<uint32_t>(::SoftmaxConfig::REDUCE_EXTRA));
    } else {
        pipe_.InitBuffer(maxBuf_, fp32Bytes);
        pipe_.InitBuffer(sumBuf_, fp32Bytes);
        pipe_.InitBuffer(correctionBuf_, fp32Bytes);
        pipe_.InitBuffer(nextSumBuf_, fp32Bytes);
    }
}

template <typename T>
__aicore__ inline LocalTensor<float> Softmax<T>::LoadFloat(int64_t offset, int32_t count)
{
    LocalTensor<T> local = inputQueue_.AllocTensor<T>();
    const DataCopyExtParams copyParams(1, static_cast<uint32_t>(count * sizeof(T)), 0, 0, 0);
    const DataCopyPadExtParams<T> padParams{false, 0, 0, 0};
    DataCopyPad(local, input_[offset], copyParams, padParams);
    inputQueue_.EnQue(local);
    local = inputQueue_.DeQue<T>();

    LocalTensor<float> values = workBuf_.Get<float>();
    if constexpr (sizeof(T) == sizeof(float)) {
        Adds<float>(values, local, 0.0f, count);
    } else {
        Cast<float, T>(values, local, RoundMode::CAST_NONE, count);
    }
    PipeBarrier<PIPE_V>();
    inputQueue_.FreeTensor(local);
    return values;
}

template <typename T>
__aicore__ inline void Softmax<T>::StoreFloat(
    int64_t offset, int32_t count, const LocalTensor<float>& values)
{
    LocalTensor<T> local = outputQueue_.AllocTensor<T>();
    if constexpr (sizeof(T) == sizeof(float)) {
        Adds<float>(local, values, 0.0f, count);
    } else {
        Cast<T, float>(local, values, RoundMode::CAST_RINT, count);
    }
    PipeBarrier<PIPE_V>();
    outputQueue_.EnQue(local);
    local = outputQueue_.DeQue<T>();
    const DataCopyExtParams copyParams(1, static_cast<uint32_t>(count * sizeof(T)), 0, 0, 0);
    DataCopyPad(output_[offset], local, copyParams);
    outputQueue_.FreeTensor(local);
}

template <typename T>
__aicore__ inline float Softmax<T>::ReduceMaximum(const LocalTensor<float>& values, int32_t count)
{
    LocalTensor<float> result = reduceBuf_.Get<float>();
    LocalTensor<float> temporary = result[8];
    ReduceMax<float>(result, values, temporary, count, false);
    SyncVToS();
    const float maximum = result.GetValue(0);
    // Do not overwrite the shared result until the scalar read completes.
    SyncSToV();
    return maximum;
}

template <typename T>
__aicore__ inline float Softmax<T>::ReduceTotal(const LocalTensor<float>& values, int32_t count)
{
    LocalTensor<float> result = reduceBuf_.Get<float>();
    LocalTensor<float> temporary = result[8];
    ReduceSum<float>(result, values, temporary, count);
    SyncVToS();
    const float sum = result.GetValue(0);
    SyncSToV();
    return sum;
}

template <typename T>
__aicore__ inline void Softmax<T>::Exponentiate(
    const LocalTensor<float>& values, float maximum, int32_t count)
{
    Adds<float>(values, values, -maximum, count);
    PipeBarrier<PIPE_V>();
    Exp<float>(values, values, count);
    PipeBarrier<PIPE_V>();
}

template <typename T>
__aicore__ inline void Softmax<T>::ProcessRow(int64_t row)
{
    const int64_t offset = row * reduce_;
    const int32_t count = static_cast<int32_t>(reduce_);
    LocalTensor<float> values = LoadFloat(offset, count);
    const float maximum = ReduceMaximum(values, count);
    Exponentiate(values, maximum, count);
    const float sum = ReduceTotal(values, count);
    Muls<float>(values, values, 1.0f / sum, count);
    PipeBarrier<PIPE_V>();
    StoreFloat(offset, count, values);
}

template <typename T>
__aicore__ inline void Softmax<T>::ProcessLongRow(int64_t row)
{
    const int64_t base = row * reduce_;
    float maximum = 0.0f;
    // Pass 1: find a global row maximum, shared by every tile.
    for (int64_t start = 0; start < reduce_;) {
        const int32_t count = TileCount(reduce_ - start);
        LocalTensor<float> values = LoadFloat(base + start, count);
        const float localMaximum = ReduceMaximum(values, count);
        if (start == 0 || localMaximum > maximum) {
            maximum = localMaximum;
        }
        start += count;
    }

    float sum = 0.0f;
    float correction = 0.0f;
    // Pass 2: combine FP32 tile sums using compensated summation.
    for (int64_t start = 0; start < reduce_;) {
        const int32_t count = TileCount(reduce_ - start);
        LocalTensor<float> values = LoadFloat(base + start, count);
        Exponentiate(values, maximum, count);
        const float adjusted = ReduceTotal(values, count) - correction;
        const float next = sum + adjusted;
        correction = (next - sum) - adjusted;
        sum = next;
        start += count;
    }

    const float inverse = 1.0f / sum;
    // Pass 3: recompute exp and normalize without a whole-row buffer.
    for (int64_t start = 0; start < reduce_;) {
        const int32_t count = TileCount(reduce_ - start);
        LocalTensor<float> values = LoadFloat(base + start, count);
        Exponentiate(values, maximum, count);
        Muls<float>(values, values, inverse, count);
        PipeBarrier<PIPE_V>();
        StoreFloat(base + start, count, values);
        start += count;
    }
}

template <typename T>
__aicore__ inline void Softmax<T>::ProcessInnerTile(int64_t task)
{
    const int64_t outer = task / innerTiles_;
    const int64_t innerStart = (task % innerTiles_) * tileSize_;
    const int32_t count = TileCount(inner_ - innerStart);
    const int64_t base = outer * reduce_ * inner_ + innerStart;
    LocalTensor<float> maximum = maxBuf_.Get<float>();
    LocalTensor<float> sum = sumBuf_.Get<float>();
    LocalTensor<float> correction = correctionBuf_.Get<float>();
    LocalTensor<float> next = nextSumBuf_.Get<float>();

    // One lane represents one independent softmax over the selected axis.
    for (int64_t r = 0; r < reduce_; ++r) {
        LocalTensor<float> values = LoadFloat(base + r * inner_, count);
        if (r == 0) {
            Adds<float>(maximum, values, 0.0f, count);
        } else {
            Max<float>(maximum, maximum, values, count);
        }
        PipeBarrier<PIPE_V>();
    }

    Duplicate<float>(sum, 0.0f, count);
    Duplicate<float>(correction, 0.0f, count);
    PipeBarrier<PIPE_V>();
    for (int64_t r = 0; r < reduce_; ++r) {
        LocalTensor<float> values = LoadFloat(base + r * inner_, count);
        Sub<float>(values, values, maximum, count);
        PipeBarrier<PIPE_V>();
        Exp<float>(values, values, count);
        PipeBarrier<PIPE_V>();
        // Kahan summation limits rounding drift for long reduction axes.
        Sub<float>(values, values, correction, count);
        PipeBarrier<PIPE_V>();
        Add<float>(next, sum, values, count);
        PipeBarrier<PIPE_V>();
        Sub<float>(correction, next, sum, count);
        PipeBarrier<PIPE_V>();
        Sub<float>(correction, correction, values, count);
        PipeBarrier<PIPE_V>();
        Adds<float>(sum, next, 0.0f, count);
        PipeBarrier<PIPE_V>();
    }

    for (int64_t r = 0; r < reduce_; ++r) {
        const int64_t offset = base + r * inner_;
        LocalTensor<float> values = LoadFloat(offset, count);
        Sub<float>(values, values, maximum, count);
        PipeBarrier<PIPE_V>();
        Exp<float>(values, values, count);
        PipeBarrier<PIPE_V>();
        Div<float>(values, values, sum, count);
        PipeBarrier<PIPE_V>();
        StoreFloat(offset, count, values);
    }
}

template <typename T>
__aicore__ inline void Softmax<T>::ProcessUnitAxis(int64_t task)
{
    const int64_t offset = task * tileSize_;
    const int32_t count = TileCount(total_ - offset);
    LocalTensor<float> values = LoadFloat(offset, count);
    // finite x -> 1; non-finite x -> NaN, as in a one-element softmax.
    Sub<float>(values, values, values, count);
    PipeBarrier<PIPE_V>();
    Exp<float>(values, values, count);
    PipeBarrier<PIPE_V>();
    StoreFloat(offset, count, values);
}

template <typename T>
__aicore__ inline void Softmax<T>::Process()
{
    for (int64_t task = beginTask_; task < endTask_; ++task) {
        if (reduce_ == 1) {
            ProcessUnitAxis(task);
        } else if (inner_ != 1) {
            ProcessInnerTile(task);
        } else if (reduce_ <= tileSize_) {
            ProcessRow(task);
        } else {
            ProcessLongRow(task);
        }
    }
}

} // namespace NsSoftmax
#endif // SOFTMAX_H






