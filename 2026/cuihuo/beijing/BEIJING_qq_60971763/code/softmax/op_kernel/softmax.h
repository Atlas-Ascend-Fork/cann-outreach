#ifndef SOFTMAX_KERNEL_H
#define SOFTMAX_KERNEL_H

#include "kernel_operator.h"
#include "softmax_tiling_data.h"

namespace NsSoftmax {
using namespace AscendC;
using namespace SoftmaxLayout;

constexpr float kInfinity = __builtin_inff();
constexpr float kQuietNaN = __builtin_nanf("");

template <typename T>
class Softmax {
public:
    __aicore__ inline void Run(GM_ADDR x, GM_ADDR y, const SoftmaxTilingData& layout)
    {
        shape_ = layout;
        const int64_t elements = layout.outer * layout.axis * layout.inner;
        x_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x), elements);
        y_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(y), elements);
        const int32_t capacity = layout.inner == 1 ? TILE : COLUMNS;
        pipe_.InitBuffer(input_, 1, capacity * sizeof(T));
        pipe_.InitBuffer(output_, 1, capacity * sizeof(T));
        // Four independent FP32 tiles. In the row path max/sum also serve as reduction scratch.
        pipe_.InitBuffer(work_, 4 * capacity * sizeof(float));
        pipe_.InitBuffer(maskBuffer_, ((capacity / 8 + 31) / 32) * 32);
        values_ = work_.Get<float>();
        temp_ = values_[capacity];
        maxima_ = values_[2 * capacity];
        sums_ = values_[3 * capacity];
        mask_ = maskBuffer_.Get<uint8_t>();

        const int64_t block = GetBlockIdx();
        const int64_t step = GetBlockNum();
        if (layout.inner == 1 && layout.axis <= SHORT_AXIS) {
            for (int64_t row = block * ROW_BATCH; row < layout.outer; row += step * ROW_BATCH) {
                PackedRows(row, Count(layout.outer - row, ROW_BATCH));
            }
        } else if (layout.inner == 1) {
            for (int64_t row = block; row < layout.outer; row += step) {
                ContiguousRow(row * layout.axis);
            }
        } else {
            const int64_t stripes = 1 + (layout.inner - 1) / COLUMNS;
            for (int64_t task = block; task < layout.outer * stripes; task += step) {
                const int64_t col = (task % stripes) * COLUMNS;
                const int64_t base = (task / stripes) * layout.axis * layout.inner + col;
                StridedColumns(base, Count(layout.inner - col, COLUMNS));
            }
        }
    }

private:
    __aicore__ inline int32_t Count(int64_t remaining, int32_t limit) const
    {
        return remaining < limit ? static_cast<int32_t>(remaining) : limit;
    }

    __aicore__ inline int32_t CompareCount(int32_t n) const { return ((n + 63) / 64) * 64; }

    template <HardEvent event>
    __aicore__ inline void Sync()
    {
        const auto id = pipe_.FetchEventID(event);
        SetFlag<event>(id);
        WaitFlag<event>(id);
    }

    __aicore__ inline void Read(int64_t offset, int32_t n)
    {
        auto raw = input_.AllocTensor<T>();
        DataCopyExtParams copy{1, static_cast<uint32_t>(n * sizeof(T)), 0, 0, 0};
        DataCopyPadExtParams<T> padding{};
        DataCopyPad(raw, x_[offset], copy, padding);
        input_.EnQue(raw);
        raw = input_.DeQue<T>();
        // Compare/Select operate on whole 64-lane repeats. Initialize all tail lanes.
        if (n % 64 != 0) {
            Duplicate(values_, 0.0f, CompareCount(n));
            PipeBarrier<PIPE_V>();
        }
        if constexpr (sizeof(T) == sizeof(float)) {
            Adds(values_, raw, 0.0f, n);
        } else {
            Cast(values_, raw, RoundMode::CAST_NONE, n);
        }
        PipeBarrier<PIPE_V>();
        input_.FreeTensor(raw);
    }

    __aicore__ inline void Write(int64_t offset, const LocalTensor<float>& data, int32_t n)
    {
        auto raw = output_.AllocTensor<T>();
        if constexpr (sizeof(T) == sizeof(float)) {
            Adds(raw, data, 0.0f, n);
        } else {
            Cast(raw, data, RoundMode::CAST_RINT, n);
        }
        output_.EnQue(raw);
        raw = output_.DeQue<T>();
        DataCopyExtParams copy{1, static_cast<uint32_t>(n * sizeof(T)), 0, 0, 0};
        DataCopyPad(y_[offset], raw, copy);
        output_.FreeTensor(raw);
        PipeBarrier<PIPE_V>();
    }

    // Mapping NaN to +inf before the maximum makes an invalid slice detectable
    // even on instructions which otherwise prefer a number over NaN in Max.
    __aicore__ inline void PrepareMax(int32_t n)
    {
        const int32_t lanes = CompareCount(n);
        Compares(mask_, values_, kInfinity, CMPMODE::LE, lanes);
        PipeBarrier<PIPE_V>();
        Select(temp_, mask_, values_, kInfinity, SELMODE::VSEL_TENSOR_SCALAR_MODE, lanes);
        PipeBarrier<PIPE_V>();
    }

    __aicore__ inline float ReductionValue()
    {
        Sync<HardEvent::V_S>();
        const float value = maxima_.GetValue(0);
        Sync<HardEvent::S_V>();
        return value;
    }

    __aicore__ inline void RowExp(float maximum, int32_t n)
    {
        Adds(values_, values_, -maximum, n);
        PipeBarrier<PIPE_V>();
        Exp(values_, values_, n);
        PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void ContiguousRow(int64_t base)
    {
        const int64_t width = shape_.axis;
        float maximum = -kInfinity;
        for (int64_t k = 0; k < width; k += TILE) {
            const int32_t n = Count(width - k, TILE);
            Read(base + k, n);
            PrepareMax(n);
            ReduceMax(maxima_, temp_, sums_, n, false);
            const float part = ReductionValue();
            maximum = part > maximum ? part : maximum;
        }

        float sum = 0.0f;
        if (maximum > -kInfinity && maximum < kInfinity) {
            for (int64_t k = 0; k < width; k += TILE) {
                const int32_t n = Count(width - k, TILE);
                if (width > TILE) {
                    Read(base + k, n);
                }
                RowExp(maximum, n);
                ReduceSum(maxima_, values_, sums_, n);
                sum += ReductionValue();
            }
        }
        const bool valid = sum > 0.0f;
        const float scale = valid ? 1.0f / sum : 0.0f;
        for (int64_t k = 0; k < width; k += TILE) {
            const int32_t n = Count(width - k, TILE);
            if (valid) {
                if (width > TILE) {
                    Read(base + k, n);
                    RowExp(maximum, n);
                }
                Muls(temp_, values_, scale, n);
            } else {
                Duplicate(temp_, kQuietNaN, n);
            }
            PipeBarrier<PIPE_V>();
            Write(base + k, temp_, n);
        }
    }

    // Batch short adjacent rows into one DMA transfer and a single vector Exp.
    __aicore__ inline void PackedRows(int64_t firstRow, int32_t rows)
    {
        const int32_t width = static_cast<int32_t>(shape_.axis);
        const int32_t n = rows * width;
        Read(firstRow * width, n);
        Sync<HardEvent::V_S>();
        auto bits = values_.ReinterpretCast<uint32_t>();
        for (int32_t start = 0; start < n; start += width) {
            float maximum = -kInfinity;
            for (int32_t k = 0; k < width; ++k) {
                if ((bits.GetValue(start + k) & 0x7fffffffU) > 0x7f800000U) {
                    maximum = kInfinity;
                    break;
                }
                const float v = values_.GetValue(start + k);
                maximum = v > maximum ? v : maximum;
            }
            const bool valid = maximum > -kInfinity && maximum < kInfinity;
            for (int32_t k = 0; k < width; ++k) {
                temp_.SetValue(start + k, valid ? values_.GetValue(start + k) - maximum : 0.0f);
            }
            // Keep a flag per row to preserve NaN and +/-inf slice semantics.
            maxima_.SetValue(start / width, valid ? 1.0f : 0.0f);
        }
        Sync<HardEvent::S_V>();
        Exp(values_, temp_, n);
        Sync<HardEvent::V_S>();
        for (int32_t start = 0; start < n; start += width) {
            float sum = 0.0f;
            for (int32_t k = 0; k < width; ++k) {
                sum += values_.GetValue(start + k);
            }
            const float scale = maxima_.GetValue(start / width) != 0.0f ? 1.0f / sum : kQuietNaN;
            for (int32_t k = 0; k < width; ++k) {
                temp_.SetValue(start + k, values_.GetValue(start + k) * scale);
            }
        }
        Sync<HardEvent::S_V>();
        Write(firstRow * width, temp_, n);
    }

    // Each lane owns one complete reduction. DMA moves contiguous columns
    // while the axis loop advances by the original ND inner stride.
    __aicore__ inline void StridedColumns(int64_t base, int32_t n)
    {
        const int32_t lanes = CompareCount(n);
        Duplicate(maxima_, -kInfinity, lanes);
        Duplicate(sums_, 0.0f, lanes);
        PipeBarrier<PIPE_V>();
        for (int64_t k = 0; k < shape_.axis; ++k) {
            Read(base + k * shape_.inner, n);
            PrepareMax(n);
            Max(maxima_, maxima_, temp_, n);
            PipeBarrier<PIPE_V>();
        }
        for (int64_t k = 0; k < shape_.axis; ++k) {
            ColumnExp(base + k * shape_.inner, n);
            Add(sums_, sums_, temp_, n);
            PipeBarrier<PIPE_V>();
        }
        Abs(temp_, maxima_, lanes);
        PipeBarrier<PIPE_V>();
        Compares(mask_, temp_, kInfinity, CMPMODE::LT, lanes);
        PipeBarrier<PIPE_V>();
        for (int64_t k = 0; k < shape_.axis; ++k) {
            const int64_t offset = base + k * shape_.inner;
            ColumnExp(offset, n);
            Div(values_, temp_, sums_, n);
            PipeBarrier<PIPE_V>();
            Select(temp_, mask_, values_, kQuietNaN, SELMODE::VSEL_TENSOR_SCALAR_MODE, lanes);
            PipeBarrier<PIPE_V>();
            Write(offset, temp_, n);
        }
    }

    __aicore__ inline void ColumnExp(int64_t offset, int32_t n)
    {
        Read(offset, n);
        Sub(temp_, values_, maxima_, n);
        PipeBarrier<PIPE_V>();
        Exp(temp_, temp_, n);
        PipeBarrier<PIPE_V>();
    }

    TPipe pipe_;
    TQue<QuePosition::VECIN, 1> input_;
    TQue<QuePosition::VECOUT, 1> output_;
    TBuf<QuePosition::VECCALC> work_, maskBuffer_;
    GlobalTensor<T> x_, y_;
    LocalTensor<float> values_, temp_, maxima_, sums_;
    LocalTensor<uint8_t> mask_;
    SoftmaxTilingData shape_;
};
} // namespace NsSoftmax
#endif
