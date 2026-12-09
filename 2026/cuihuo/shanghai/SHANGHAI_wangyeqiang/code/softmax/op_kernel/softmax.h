#ifndef SOFTMAX_H
#define SOFTMAX_H

#include "kernel_operator.h"
#include "softmax_tiling_data.h"
#include "softmax_tiling_key.h"
#include <type_traits>

namespace NsSoftmax {
using namespace AscendC;

template <typename T>
class Softmax {
public:
    __aicore__ inline void Run(GM_ADDR x, GM_ADDR y, const SoftmaxTilingData& tiling)
    {
        const int64_t axis = tiling.axis;
        const int64_t inner = tiling.inner;
        if (axis == 0 || inner == 0 || tiling.blockFactor == 0) {
            return;
        }
        tile_ = tiling.ubFactor;
        const int64_t tiles = (inner + tile_ - 1) / tile_;
        const int64_t begin = GetBlockIdx() * tiling.blockFactor;
        const int64_t end = MinValue(begin + tiling.blockFactor, tiling.outer * tiles);
        if (begin >= end) {
            return;
        }

        input_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x), tiling.outer * axis * inner);
        output_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(y), tiling.outer * axis * inner);
        pipe_.InitBuffer(inQueue_, 1, tile_ * sizeof(T));
        pipe_.InitBuffer(outQueue_, 1, tile_ * sizeof(T));
        pipe_.InitBuffer(values_, tile_ * sizeof(float));
        pipe_.InitBuffer(maxima_, tile_ * sizeof(float));
        pipe_.InitBuffer(sums_, tile_ * sizeof(float));
        pipe_.InitBuffer(result_, 32);

        for (int64_t work = begin; work < end; ++work) {
            if (inner == 1) {
                LastAxis(work * axis, axis);
            } else {
                const int64_t column = work % tiles * tile_;
                const int64_t start = work / tiles * axis * inner + column;
                InnerAxis(start, axis, inner, MinValue(inner - column, tile_));
            }
        }
    }

private:
    __aicore__ inline static int64_t MinValue(int64_t a, int64_t b)
    {
        return a < b ? a : b;
    }

    template<HardEvent event>
    __aicore__ inline void Sync()
    {
        const auto id = pipe_.FetchEventID(event);
        SetFlag<event>(id);
        WaitFlag<event>(id);
    }

    __aicore__ inline void Read(LocalTensor<float> dst, int64_t offset, int32_t count)
    {
        const DataCopyExtParams copy{1, static_cast<uint32_t>(count * sizeof(T)), 0, 0, 0};
        const DataCopyPadExtParams<T> pad{false, 0, 0, T{}};
        auto src = inQueue_.AllocTensor<T>();
        DataCopyPad(src, input_[offset], copy, pad);
        inQueue_.EnQue(src);
        src = inQueue_.DeQue<T>();
        if constexpr (std::is_same_v<T, float>) {
            Adds(dst, src, 0.0f, count);
        } else {
            Cast(dst, src, RoundMode::CAST_NONE, count);
        }
        inQueue_.FreeTensor(src);
        PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void Write(LocalTensor<float> src, int64_t offset, int32_t count)
    {
        auto dst = outQueue_.AllocTensor<T>();
        if constexpr (std::is_same_v<T, float>) {
            Adds(dst, src, 0.0f, count);
        } else {
            Cast(dst, src, RoundMode::CAST_RINT, count);
        }
        outQueue_.EnQue(dst);
        dst = outQueue_.DeQue<T>();
        const DataCopyExtParams copy{1, static_cast<uint32_t>(count * sizeof(T)), 0, 0, 0};
        DataCopyPad(output_[offset], dst, copy);
        outQueue_.FreeTensor(dst);
    }

    __aicore__ inline float Reduce(LocalTensor<float> src, int32_t count, bool maximum)
    {
        auto reduced = result_.Get<float>();
        auto scratch = maxima_.Get<float>();
        if (maximum) {
            ReduceMax(reduced, src, scratch, count, false);
        } else {
            ReduceSum(reduced, src, scratch, count);
        }
        Sync<HardEvent::V_S>();
        const float value = reduced.GetValue(0);
        Sync<HardEvent::S_V>();
        return value;
    }

    __aicore__ inline void ExpShift(LocalTensor<float> data, float maximum, int32_t count)
    {
        Adds(data, data, -maximum, count);
        PipeBarrier<PIPE_V>();
        Exp(data, data, count);
        PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void LastAxis(int64_t base, int64_t length)
    {
        auto data = values_.Get<float>();
        if (length <= tile_) {
            Read(data, base, length);
            const float maximum = Reduce(data, length, true);
            ExpShift(data, maximum, length);
            const float sum = Reduce(data, length, false);
            Muls(data, data, 1.0f / sum, length);
            PipeBarrier<PIPE_V>();
            Write(data, base, length);
            return;
        }

        float maximum = -__builtin_inff();
        for (int64_t offset = 0; offset < length; offset += tile_) {
            const int32_t count = MinValue(length - offset, tile_);
            Read(data, base + offset, count);
            const float localMax = Reduce(data, count, true);
            if (localMax > maximum) {
                maximum = localMax;
            }
        }
        float sum = 0.0f;
        for (int64_t offset = 0; offset < length; offset += tile_) {
            const int32_t count = MinValue(length - offset, tile_);
            Read(data, base + offset, count);
            ExpShift(data, maximum, count);
            sum += Reduce(data, count, false);
        }
        for (int64_t offset = 0; offset < length; offset += tile_) {
            const int32_t count = MinValue(length - offset, tile_);
            Read(data, base + offset, count);
            ExpShift(data, maximum, count);
            Muls(data, data, 1.0f / sum, count);
            PipeBarrier<PIPE_V>();
            Write(data, base + offset, count);
        }
    }

    __aicore__ inline void InnerAxis(int64_t base, int64_t axis, int64_t stride, int32_t count)
    {
        auto data = values_.Get<float>();
        auto maximum = maxima_.Get<float>();
        auto sum = sums_.Get<float>();
        Read(maximum, base, count);
        for (int64_t row = 1; row < axis; ++row) {
            Read(data, base + row * stride, count);
            Max(maximum, maximum, data, count);
            PipeBarrier<PIPE_V>();
        }
        Duplicate(sum, 0.0f, count);
        PipeBarrier<PIPE_V>();
        for (int64_t row = 0; row < axis; ++row) {
            Read(data, base + row * stride, count);
            Sub(data, data, maximum, count);
            PipeBarrier<PIPE_V>();
            Exp(data, data, count);
            PipeBarrier<PIPE_V>();
            Add(sum, sum, data, count);
            PipeBarrier<PIPE_V>();
        }
        for (int64_t row = 0; row < axis; ++row) {
            const int64_t offset = base + row * stride;
            Read(data, offset, count);
            Sub(data, data, maximum, count);
            PipeBarrier<PIPE_V>();
            Exp(data, data, count);
            PipeBarrier<PIPE_V>();
            Div(data, data, sum, count);
            PipeBarrier<PIPE_V>();
            Write(data, offset, count);
        }
    }

    TPipe pipe_;
    TQue<QuePosition::VECIN, 1> inQueue_;
    TQue<QuePosition::VECOUT, 1> outQueue_;
    TBuf<QuePosition::VECCALC> values_, maxima_, sums_, result_;
    GlobalTensor<T> input_, output_;
    int64_t tile_;
};
}
#endif
