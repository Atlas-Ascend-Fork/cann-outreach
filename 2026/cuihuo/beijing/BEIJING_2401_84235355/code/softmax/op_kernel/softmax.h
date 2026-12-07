#ifndef SOFTMAX_H
#define SOFTMAX_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "softmax_tiling_data.h"
#include "softmax_tiling_key.h"

namespace NsSoftmax {
using namespace AscendC;

template <typename T>
class Softmax {
public:
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, const SoftmaxTilingData& tiling)
    {
        axis_ = tiling.axisSize;
        inner_ = tiling.innerSize;
        tile_ = static_cast<int32_t>(tiling.ubFactor);
        first_ = GetBlockIdx() * tiling.blockFactor;
        last_ = first_;
        if (tiling.totalNum == 0) {
            return;
        }

        innerTiles_ = (inner_ + tile_ - 1) / tile_;
        const int64_t outer = tiling.totalNum / axis_ / inner_;
        last_ = Smaller(first_ + tiling.blockFactor, outer * innerTiles_);
        input_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x), tiling.totalNum);
        output_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(y), tiling.totalNum);
        pipe_.InitBuffer(inputQueue_, 1, tile_ * sizeof(T));
        pipe_.InitBuffer(outputQueue_, 1, tile_ * sizeof(T));
        pipe_.InitBuffer(values_, tile_ * sizeof(float));
        pipe_.InitBuffer(maxima_, tile_ * sizeof(float));
        pipe_.InitBuffer(sums_, tile_ * sizeof(float));
    }

    __aicore__ inline void Process()
    {
        for (int64_t item = first_; item < last_; ++item) {
            if (inner_ == 1) {
                ProcessRow(item * axis_);
            } else {
                const int64_t innerOffset = (item % innerTiles_) * tile_;
                const int64_t base = (item / innerTiles_) * axis_ * inner_ + innerOffset;
                ProcessColumns(base, static_cast<int32_t>(Smaller(tile_, inner_ - innerOffset)));
            }
        }
    }

private:
    __aicore__ inline static int64_t Smaller(int64_t left, int64_t right)
    {
        return left < right ? left : right;
    }

    __aicore__ inline void Load(int64_t offset, int32_t count, const LocalTensor<float>& values)
    {
        auto inputLocal = inputQueue_.AllocTensor<T>();
        const DataCopyExtParams copy{1, static_cast<uint32_t>(count * sizeof(T)), 0, 0, 0};
        const DataCopyPadExtParams<T> pad{false, 0, 0, 0};
        DataCopyPad(inputLocal, input_[offset], copy, pad);
        inputQueue_.EnQue(inputLocal);
        auto ready = inputQueue_.DeQue<T>();
        if constexpr (__is_same(T, float)) {
            Adds(values, ready, 0.0f, count);
        } else {
            Cast(values, ready, RoundMode::CAST_NONE, count);
        }
        PipeBarrier<PIPE_V>();
        inputQueue_.FreeTensor(ready);
    }

    __aicore__ inline void Store(int64_t offset, int32_t count, const LocalTensor<float>& values)
    {
        auto dest = outputQueue_.AllocTensor<T>();
        if constexpr (__is_same(T, float)) {
            Adds(dest, values, 0.0f, count);
        } else if constexpr (__is_same(T, half)) {
            Cast(dest, values, RoundMode::CAST_NONE, count);
        } else {
            Cast(dest, values, RoundMode::CAST_RINT, count);
        }
        outputQueue_.EnQue(dest);
        auto ready = outputQueue_.DeQue<T>();
        const DataCopyExtParams copy{1, static_cast<uint32_t>(count * sizeof(T)), 0, 0, 0};
        DataCopyPad(output_[offset], ready, copy);
        outputQueue_.FreeTensor(ready);
    }

    __aicore__ inline float ReadReduction(const LocalTensor<float>& result)
    {
        auto eventId = static_cast<event_t>(pipe_.FetchEventID(HardEvent::V_S));
        SetFlag<HardEvent::V_S>(eventId);
        WaitFlag<HardEvent::V_S>(eventId);
        return result.GetValue(0);
    }

    __aicore__ inline void Exponentiate(const LocalTensor<float>& values, float maximum, int32_t count)
    {
        Adds(values, values, -maximum, count);
        PipeBarrier<PIPE_V>();
        Exp(values, values, count);
        PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void ProcessRow(int64_t base)
    {
        const auto values = values_.Get<float>();
        const auto reduced = maxima_.Get<float>();
        const auto scratch = sums_.Get<float>();
        float maximum = -__builtin_inff();
        for (int64_t start = 0; start < axis_; start += tile_) {
            const auto count = static_cast<int32_t>(Smaller(tile_, axis_ - start));
            Load(base + start, count, values);
            ReduceMax(reduced, values, scratch, count, false);
            const float localMax = ReadReduction(reduced);
            maximum = localMax > maximum ? localMax : maximum;
        }
        float sum = 0.0f;
        for (int64_t start = 0; start < axis_; start += tile_) {
            const auto count = static_cast<int32_t>(Smaller(tile_, axis_ - start));
            if (axis_ > tile_) {
                Load(base + start, count, values);
            }
            Exponentiate(values, maximum, count);
            ReduceSum(reduced, values, scratch, count);
            sum += ReadReduction(reduced);
        }
        const float inverseSum = 1.0f / sum;
        for (int64_t start = 0; start < axis_; start += tile_) {
            const auto count = static_cast<int32_t>(Smaller(tile_, axis_ - start));
            if (axis_ > tile_) {
                Load(base + start, count, values);
                Exponentiate(values, maximum, count);
            }
            Muls(values, values, inverseSum, count);
            PipeBarrier<PIPE_V>();
            Store(base + start, count, values);
        }
    }

    __aicore__ inline void ProcessColumns(int64_t base, int32_t count)
    {
        const auto values = values_.Get<float>();
        const auto maxima = maxima_.Get<float>();
        const auto sums = sums_.Get<float>();
        Duplicate(maxima, -__builtin_inff(), count);
        Duplicate(sums, 0.0f, count);
        for (int64_t j = 0; j < axis_; ++j) {
            Load(base + j * inner_, count, values);
            Max(maxima, maxima, values, count);
            PipeBarrier<PIPE_V>();
        }
        for (int64_t j = 0; j < axis_; ++j) {
            Load(base + j * inner_, count, values);
            Sub(values, values, maxima, count);
            PipeBarrier<PIPE_V>();
            Exp(values, values, count);
            PipeBarrier<PIPE_V>();
            Add(sums, sums, values, count);
            PipeBarrier<PIPE_V>();
        }
        for (int64_t j = 0; j < axis_; ++j) {
            const int64_t offset = base + j * inner_;
            Load(offset, count, values);
            Sub(values, values, maxima, count);
            PipeBarrier<PIPE_V>();
            Exp(values, values, count);
            PipeBarrier<PIPE_V>();
            Div(values, values, sums, count);
            PipeBarrier<PIPE_V>();
            Store(offset, count, values);
        }
    }

    TPipe pipe_;
    TQue<QuePosition::VECIN, 1> inputQueue_;
    TQue<QuePosition::VECOUT, 1> outputQueue_;
    TBuf<QuePosition::VECCALC> values_;
    TBuf<QuePosition::VECCALC> maxima_;
    TBuf<QuePosition::VECCALC> sums_;
    GlobalTensor<T> input_;
    GlobalTensor<T> output_;
    int64_t first_ = 0;
    int64_t last_ = 0;
    int64_t axis_ = 0;
    int64_t inner_ = 1;
    int64_t innerTiles_ = 1;
    int32_t tile_ = 0;
};
} // namespace NsSoftmax

#endif
