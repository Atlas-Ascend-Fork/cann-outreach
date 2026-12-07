#ifndef SOFTMAX_H
#define SOFTMAX_H
#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "softmax_tiling_data.h"
#include "softmax_tiling_key.h"
namespace NsSoftmax {
using namespace AscendC;
constexpr uint32_t TILE = 8192;
constexpr uint32_t COLS = 256;
constexpr uint32_t ROWS = 32;
template <typename T>
class Softmax {
public:
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, const SoftmaxTilingData* data)
    {
        reduce_ = data->reduce; inner_ = data->inner; tasks_ = data->tasks;
        x_.SetGlobalBuffer((__gm__ T*)x); y_.SetGlobalBuffer((__gm__ T*)y);
        pipe_.InitBuffer(in_, 1, TILE * sizeof(T));
        pipe_.InitBuffer(out_, 1, TILE * sizeof(T));
        pipe_.InitBuffer(work_, TILE * sizeof(float));
        pipe_.InitBuffer(tmp_, TILE * sizeof(float));
        pipe_.InitBuffer(max_, COLS * sizeof(float));
        pipe_.InitBuffer(sum_, COLS * sizeof(float));
    }
    __aicore__ inline void Process()
    {
        for (int64_t task = GetBlockIdx(); task < tasks_; task += GetBlockNum()) {
            if (inner_ == 1) LastAxis(task); else StridedAxis(task);
        }
    }
private:
    __aicore__ inline uint32_t MinCount(int64_t left, uint32_t limit)
    { return left < limit ? static_cast<uint32_t>(left) : limit; }
    __aicore__ inline float NegInf()
    {
        union { uint32_t u; float f; } v; v.u = 0xff800000U; return v.f;
    }
    __aicore__ inline void Read(int64_t offset, uint32_t rows, uint32_t cols, int64_t pitch)
    {
        auto raw = in_.AllocTensor<T>();
        DataCopyExtParams params{static_cast<uint16_t>(rows), static_cast<uint32_t>(cols * sizeof(T)),
            static_cast<uint32_t>((pitch - cols) * sizeof(T)), 0, 0};
        DataCopyPadExtParams<T> padding{}; padding.isPad = false;
        DataCopyPad(raw, x_[offset], params, padding);
        in_.EnQue(raw); raw = in_.DeQue<T>();
        const uint32_t stride = ((cols * sizeof(T) + 31) / 32) * (32 / sizeof(T));
        auto work = work_.Get<float>();
        if constexpr (sizeof(T) == 4) Adds(work, raw, 0.0f, rows * stride);
        else Cast(work, raw, RoundMode::CAST_NONE, rows * stride);
        PipeBarrier<PIPE_V>(); in_.FreeTensor(raw);
    }
    __aicore__ inline void Write(int64_t offset, uint32_t rows, uint32_t cols, int64_t pitch)
    {
        auto raw = out_.AllocTensor<T>();
        const uint32_t stride = ((cols * sizeof(T) + 31) / 32) * (32 / sizeof(T));
        auto work = work_.Get<float>();
        if constexpr (sizeof(T) == 4) Adds(raw, work, 0.0f, rows * stride);
        else Cast(raw, work, RoundMode::CAST_RINT, rows * stride);
        out_.EnQue(raw); raw = out_.DeQue<T>();
        DataCopyExtParams params{static_cast<uint16_t>(rows), static_cast<uint32_t>(cols * sizeof(T)), 0,
            static_cast<uint32_t>((pitch - cols) * sizeof(T)), 0};
        DataCopyPad(y_[offset], raw, params); out_.FreeTensor(raw);
    }
    __aicore__ inline float Scalar(const LocalTensor<float>& value)
    {
        SetFlag<HardEvent::V_S>(EVENT_ID0); WaitFlag<HardEvent::V_S>(EVENT_ID0);
        return value.GetValue(0);
    }
    __aicore__ inline void LastAxis(int64_t row)
    {
        auto work = work_.Get<float>(); auto tmp = tmp_.Get<float>();
        auto max = max_.Get<float>(); auto sum = sum_.Get<float>();
        float maximum = NegInf(); const int64_t start = row * reduce_;
        for (int64_t r = 0; r < reduce_; r += TILE) {
            uint32_t n = MinCount(reduce_ - r, TILE); Read(start + r, 1, n, n);
            ReduceMax(max, work, tmp, n, false);
            float current = Scalar(max); maximum = current > maximum ? current : maximum;
        }
        float total = 0.0f;
        for (int64_t r = 0; r < reduce_; r += TILE) {
            uint32_t n = MinCount(reduce_ - r, TILE); Read(start + r, 1, n, n);
            Adds(work, work, -maximum, n); PipeBarrier<PIPE_V>();
            Exp(work, work, n); PipeBarrier<PIPE_V>();
            ReduceSum(sum, work, tmp, n); total += Scalar(sum);
        }
        for (int64_t r = 0; r < reduce_; r += TILE) {
            uint32_t n = MinCount(reduce_ - r, TILE); Read(start + r, 1, n, n);
            Adds(work, work, -maximum, n); PipeBarrier<PIPE_V>();
            Exp(work, work, n); PipeBarrier<PIPE_V>();
            Muls(work, work, 1.0f / total, n); PipeBarrier<PIPE_V>();
            Write(start + r, 1, n, n);
        }
    }
    __aicore__ inline void StridedAxis(int64_t task)
    {
        const int64_t tiles = (inner_ + COLS - 1) / COLS;
        const int64_t outer = task / tiles, column = (task % tiles) * COLS;
        const uint32_t cols = MinCount(inner_ - column, COLS);
        const uint32_t stride = ((cols * sizeof(T) + 31) / 32) * (32 / sizeof(T));
        const int64_t start = outer * reduce_ * inner_ + column;
        auto work = work_.Get<float>(); auto max = max_.Get<float>(); auto sum = sum_.Get<float>();
        Duplicate(max, NegInf(), COLS); Duplicate(sum, 0.0f, COLS); PipeBarrier<PIPE_V>();
        for (int64_t r = 0; r < reduce_; r += ROWS) {
            const uint32_t rows = MinCount(reduce_ - r, ROWS); Read(start + r * inner_, rows, cols, inner_);
            for (uint32_t i = 0; i < rows; ++i) {
                Max(max, max, work[i * stride], cols); PipeBarrier<PIPE_V>();
            }
        }
        for (int64_t r = 0; r < reduce_; r += ROWS) {
            const uint32_t rows = MinCount(reduce_ - r, ROWS); Read(start + r * inner_, rows, cols, inner_);
            for (uint32_t i = 0; i < rows; ++i) {
                auto part = work[i * stride]; Sub(part, part, max, cols); PipeBarrier<PIPE_V>();
                Exp(part, part, cols); PipeBarrier<PIPE_V>(); Add(sum, sum, part, cols); PipeBarrier<PIPE_V>();
            }
        }
        for (int64_t r = 0; r < reduce_; r += ROWS) {
            const uint32_t rows = MinCount(reduce_ - r, ROWS); Read(start + r * inner_, rows, cols, inner_);
            for (uint32_t i = 0; i < rows; ++i) {
                auto part = work[i * stride]; Sub(part, part, max, cols); PipeBarrier<PIPE_V>();
                Exp(part, part, cols); PipeBarrier<PIPE_V>(); Div(part, part, sum, cols); PipeBarrier<PIPE_V>();
            }
            Write(start + r * inner_, rows, cols, inner_);
        }
    }
    TPipe pipe_;
    TQue<QuePosition::VECIN, 1> in_;
    TQue<QuePosition::VECOUT, 1> out_;
    TBuf<TPosition::VECCALC> work_, tmp_, max_, sum_;
    GlobalTensor<T> x_, y_;
    int64_t reduce_, inner_, tasks_;
};
}
#endif
