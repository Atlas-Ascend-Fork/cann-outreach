#ifndef SOFTMAX_H_
#define SOFTMAX_H_

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "softmax_tiling_data.h"
#include "softmax_tiling_key.h"

namespace NsSoftmax {
using namespace AscendC;

constexpr uint32_t kFloatBlock = 32 / sizeof(float);
constexpr uint32_t kVectorWidth = 256 / sizeof(float);

__aicore__ inline uint32_t RoundUp(uint32_t size, uint32_t alignment)
{
    return (size + alignment - 1) / alignment * alignment;
}

__aicore__ inline float Infinity()
{
    return __builtin_inff();
}

__aicore__ inline float QuietNaN()
{
    return __builtin_nanf("");
}

template <typename T>
class Softmax {
public:
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, const SoftmaxTilingData& tiling)
    {
        total_ = tiling.totalNum;
        axis_ = tiling.axisLength;
        inner_ = tiling.innerLength;
        tasks_ = tiling.taskCount;
        tile_ = tiling.tileLength;
        if (tasks_ == 0) {
            return;
        }
        input_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x), total_);
        output_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(y), total_);
        pipe_.InitBuffer(inputQueue_, 1, tile_ * sizeof(T));
        pipe_.InitBuffer(outputQueue_, 1, tile_ * sizeof(T));
        pipe_.InitBuffer(valuesBuffer_, tile_ * sizeof(float));
        pipe_.InitBuffer(temporaryBuffer_, tile_ * sizeof(float));
        pipe_.InitBuffer(auxBuffer_, tile_ * sizeof(float));
        pipe_.InitBuffer(maskBuffer_, RoundUp(tile_ / 8, 32));
        pipe_.InitBuffer(reductionBuffer_, 32);
        if (inner_ != 1) {
            pipe_.InitBuffer(maxBuffer_, tile_ * sizeof(float));
            pipe_.InitBuffer(sumBuffer_, tile_ * sizeof(float));
        } else if (axis_ == 2) {
            pipe_.InitBuffer(maxBuffer_, tile_ * sizeof(float));
            pipe_.InitBuffer(pairOffsetsBuffer_, tile_ * sizeof(uint32_t));
            auto offsets = pairOffsetsBuffer_.Get<uint32_t>();
            for (uint32_t i = 0; i < tile_; ++i) {
                offsets.SetValue(i, (i ^ 1U) * sizeof(float));
            }
            const auto event = pipe_.FetchEventID(HardEvent::S_V);
            SetFlag<HardEvent::S_V>(event);
            WaitFlag<HardEvent::S_V>(event);
        }
    }

    __aicore__ inline void Process()
    {
        const uint64_t blocks = GetBlockNum();
        for (uint64_t task = GetBlockIdx(); task < tasks_; task += blocks) {
            if (inner_ != 1) {
                ProcessColumnTile(task);
            } else if (axis_ <= 2) {
                ProcessShortRows(task);
            } else {
                ProcessRow(task * axis_);
            }
        }
    }

private:
    __aicore__ inline uint32_t TileCount(uint64_t remaining) const
    {
        return static_cast<uint32_t>(remaining < tile_ ? remaining : tile_);
    }

    __aicore__ inline LocalTensor<float> Load(uint64_t offset, uint32_t count)
    {
        auto raw = inputQueue_.template AllocTensor<T>();
        const DataCopyExtParams copy{1, static_cast<uint32_t>(count * sizeof(T)), 0, 0, 0};
        const DataCopyPadExtParams<T> pad{false, 0, 0, T{}};
        DataCopyPad(raw, input_[offset], copy, pad);
        inputQueue_.EnQue(raw);
        raw = inputQueue_.template DeQue<T>();
        auto values = valuesBuffer_.Get<float>();
        const uint32_t aligned = RoundUp(count, kFloatBlock);
        if constexpr (sizeof(T) == sizeof(float)) {
            DataCopy(values, raw.template ReinterpretCast<float>(), aligned);
        } else {
            Cast(values, raw, RoundMode::CAST_NONE, aligned);
        }
        PipeBarrier<PIPE_V>();
        inputQueue_.FreeTensor(raw);
        return values;
    }

    __aicore__ inline void Store(uint64_t offset, uint32_t count, const LocalTensor<float>& values)
    {
        auto raw = outputQueue_.template AllocTensor<T>();
        const uint32_t aligned = RoundUp(count, kFloatBlock);
        if constexpr (sizeof(T) == sizeof(float)) {
            DataCopy(raw.template ReinterpretCast<float>(), values, aligned);
        } else {
            Cast(raw, values, RoundMode::CAST_RINT, aligned);
        }
        outputQueue_.EnQue(raw);
        raw = outputQueue_.template DeQue<T>();
        const DataCopyExtParams copy{1, static_cast<uint32_t>(count * sizeof(T)), 0, 0, 0};
        DataCopyPad(output_[offset], raw, copy);
        outputQueue_.FreeTensor(raw);
    }

    // Mark slices that contain NaN with a positive infinite maximum.
    __aicore__ inline LocalTensor<float> ForMaximum(const LocalTensor<float>& values, uint32_t count)
    {
        auto mask = maskBuffer_.Get<uint8_t>();
        auto cleaned = temporaryBuffer_.Get<float>();
        const uint32_t aligned = RoundUp(count, kVectorWidth);
        Compare(mask, values, values, CMPMODE::EQ, aligned);
        PipeBarrier<PIPE_V>();
        Select(cleaned, mask, values, Infinity(), SELMODE::VSEL_TENSOR_SCALAR_MODE, aligned);
        PipeBarrier<PIPE_V>();
        return cleaned;
    }

    __aicore__ inline void MarkInvalid(const LocalTensor<float>& values, const LocalTensor<float>& maxima, uint32_t count)
    {
        auto mask = maskBuffer_.Get<uint8_t>();
        auto replacement = auxBuffer_.Get<float>();
        const uint32_t aligned = RoundUp(count, kVectorWidth);
        Compares(mask, maxima, Infinity(), CMPMODE::LT, aligned);
        PipeBarrier<PIPE_V>();
        Select(replacement, mask, values, QuietNaN(), SELMODE::VSEL_TENSOR_SCALAR_MODE, aligned);
        PipeBarrier<PIPE_V>();
        Compares(mask, maxima, -Infinity(), CMPMODE::GT, aligned);
        PipeBarrier<PIPE_V>();
        Select(values, mask, replacement, QuietNaN(), SELMODE::VSEL_TENSOR_SCALAR_MODE, aligned);
        PipeBarrier<PIPE_V>();
    }

    __aicore__ inline float ScalarResult(const LocalTensor<float>& result)
    {
        const auto event = pipe_.FetchEventID(HardEvent::V_S);
        SetFlag<HardEvent::V_S>(event);
        WaitFlag<HardEvent::V_S>(event);
        return result.GetValue(0);
    }

    __aicore__ inline void ProcessRow(uint64_t start)
    {
        auto values = valuesBuffer_.Get<float>();
        auto reduction = reductionBuffer_.Get<float>();
        auto work = auxBuffer_.Get<float>();
        float maximum = -Infinity();
        for (uint64_t position = 0; position < axis_; position += tile_) {
            const auto count = TileCount(axis_ - position);
            values = Load(start + position, count);
            auto cleaned = ForMaximum(values, count);
            ReduceMax(reduction, cleaned, work, count, false);
            const float tileMax = ScalarResult(reduction);
            maximum = tileMax > maximum ? tileMax : maximum;
        }

        const bool invalid = maximum == Infinity() || maximum == -Infinity();
        float sum = 0.0f;
        if (!invalid) {
            for (uint64_t position = 0; position < axis_; position += tile_) {
                const auto count = TileCount(axis_ - position);
                if (axis_ > tile_) {
                    values = Load(start + position, count);
                }
                Adds(values, values, -maximum, count);
                PipeBarrier<PIPE_V>();
                Exp(values, values, count);
                PipeBarrier<PIPE_V>();
                ReduceSum(reduction, values, work, count);
                sum += ScalarResult(reduction);
            }
        }

        const float reciprocal = invalid ? 0.0f : 1.0f / sum;
        for (uint64_t position = 0; position < axis_; position += tile_) {
            const auto count = TileCount(axis_ - position);
            if (invalid) {
                Duplicate(values, QuietNaN(), count);
            } else {
                if (axis_ > tile_) {
                    values = Load(start + position, count);
                    Adds(values, values, -maximum, count);
                    PipeBarrier<PIPE_V>();
                    Exp(values, values, count);
                    PipeBarrier<PIPE_V>();
                }
                Muls(values, values, reciprocal, count);
            }
            PipeBarrier<PIPE_V>();
            Store(start + position, count, values);
        }
    }

    __aicore__ inline void ProcessShortRows(uint64_t task)
    {
        const uint64_t offset = task * tile_;
        const uint32_t count = TileCount(total_ - offset);
        auto values = Load(offset, count);
        auto cleaned = ForMaximum(values, count);
        if (axis_ == 1) {
            Duplicate(values, 1.0f, count);
            PipeBarrier<PIPE_V>();
            MarkInvalid(values, cleaned, count);
            Store(offset, count, values);
            return;
        }
        auto peer = auxBuffer_.Get<float>();
        auto maxima = maxBuffer_.Get<float>();
        auto offsets = pairOffsetsBuffer_.Get<uint32_t>();
        Gather(peer, cleaned, offsets, 0U, count);
        PipeBarrier<PIPE_V>();
        Max(maxima, cleaned, peer, count);
        PipeBarrier<PIPE_V>();
        Sub(values, cleaned, maxima, count);
        Sub(peer, peer, maxima, count);
        PipeBarrier<PIPE_V>();
        Exp(values, values, count);
        Exp(peer, peer, count);
        PipeBarrier<PIPE_V>();
        Add(peer, values, peer, count);
        PipeBarrier<PIPE_V>();
        Div(values, values, peer, count);
        PipeBarrier<PIPE_V>();
        MarkInvalid(values, maxima, count);
        Store(offset, count, values);
    }

    __aicore__ inline void ProcessColumnTile(uint64_t task)
    {
        const uint64_t tilesPerOuter = (inner_ + tile_ - 1) / tile_;
        const uint64_t column = (task % tilesPerOuter) * tile_;
        const uint64_t start = (task / tilesPerOuter) * axis_ * inner_ + column;
        const uint32_t count = TileCount(inner_ - column);
        const uint32_t aligned = RoundUp(count, kVectorWidth);
        auto maxima = maxBuffer_.Get<float>();
        auto sums = sumBuffer_.Get<float>();
        Duplicate(maxima, -Infinity(), aligned);
        Duplicate(sums, 0.0f, aligned);
        PipeBarrier<PIPE_V>();
        for (uint64_t row = 0; row < axis_; ++row) {
            auto values = Load(start + row * inner_, count);
            auto cleaned = ForMaximum(values, count);
            Max(maxima, maxima, cleaned, aligned);
            PipeBarrier<PIPE_V>();
        }
        for (uint64_t row = 0; row < axis_; ++row) {
            auto values = Load(start + row * inner_, count);
            Sub(values, values, maxima, count);
            PipeBarrier<PIPE_V>();
            Exp(values, values, count);
            PipeBarrier<PIPE_V>();
            Add(sums, sums, values, count);
            PipeBarrier<PIPE_V>();
        }
        for (uint64_t row = 0; row < axis_; ++row) {
            const uint64_t offset = start + row * inner_;
            auto values = Load(offset, count);
            Sub(values, values, maxima, count);
            PipeBarrier<PIPE_V>();
            Exp(values, values, count);
            PipeBarrier<PIPE_V>();
            Div(values, values, sums, count);
            PipeBarrier<PIPE_V>();
            MarkInvalid(values, maxima, count);
            Store(offset, count, values);
        }
    }

    TPipe pipe_;
    TQue<QuePosition::VECIN, 1> inputQueue_;
    TQue<QuePosition::VECOUT, 1> outputQueue_;
    TBuf<TPosition::VECCALC> valuesBuffer_, temporaryBuffer_, auxBuffer_, maskBuffer_;
    TBuf<TPosition::VECCALC> reductionBuffer_, maxBuffer_, sumBuffer_, pairOffsetsBuffer_;
    GlobalTensor<T> input_, output_;
    uint64_t total_, axis_, inner_, tasks_;
    uint32_t tile_;
};
}  // namespace NsSoftmax
#endif
