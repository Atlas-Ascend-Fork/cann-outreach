#ifndef SOFTMAX_H
#define SOFTMAX_H
#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "softmax_tiling_data.h"
#include "softmax_tiling_key.h"
#include <type_traits>

namespace NsSoftmax {
using namespace AscendC;

template<class T>
class Softmax {
public:
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, const SoftmaxTilingData* t) {
        outer = t->outer; axis = t->axis; inner = t->inner; capacity = t->capacity;
        xGm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x));
        yGm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(y));
        pipe.InitBuffer(in, 1, capacity * sizeof(T));
        pipe.InitBuffer(out, 1, capacity * sizeof(T));
        pipe.InitBuffer(values, capacity * sizeof(float));
        pipe.InitBuffer(scratch, capacity * sizeof(float));
        pipe.InitBuffer(stats, 2 * 128 * sizeof(float));
        if (axis == 2 && inner == 1) pipe.InitBuffer(indices, capacity * sizeof(uint32_t));
    }

    __aicore__ inline void Process() {
        if (!outer || !axis || !inner) return;
        if (inner == 1 && axis == 2) { Pairs(); return; }
        if (inner == 1) {
            for (int64_t r = GetBlockIdx(); r < outer; r += GetBlockNum()) Row(r * axis);
            return;
        }
        const int32_t width = inner >= 128 ? 128 : static_cast<int32_t>((inner + 15) / 16 * 16);
        const int64_t strips = (inner + width - 1) / width;
        for (int64_t i = GetBlockIdx(); i < outer * strips; i += GetBlockNum()) {
            int64_t column = (i % strips) * width;
            Strip(i / strips * axis * inner + column, Count(inner - column, width), capacity / width);
        }
    }

private:
    __aicore__ inline int32_t Count(int64_t left, int32_t limit) { return left < limit ? left : limit; }

    // DataCopyPad rounds each UB row to a 32-byte boundary. The GM stride is in bytes.
    __aicore__ inline void Load(int64_t pos, int32_t rows, int32_t n, int32_t pitch) {
        auto x = in.template AllocTensor<T>();
        uint32_t skip = rows == 1 ? 0 : static_cast<uint32_t>((inner - n) * sizeof(T));
        DataCopyExtParams transfer{static_cast<uint16_t>(rows), static_cast<uint32_t>(n * sizeof(T)), skip, 0, 0};
        DataCopyPadExtParams<T> pad{false, 0, 0, 0};
        DataCopyPad(x, xGm[pos], transfer, pad);
        in.EnQue(x);
        auto ready = in.template DeQue<T>();
        auto v = values.Get<float>();
        if constexpr (std::is_same<T, float>::value) Adds(v, ready, 0.0f, rows * pitch);
        else Cast(v, ready, RoundMode::CAST_NONE, rows * pitch);
        in.FreeTensor(ready);
        PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void Store(int64_t pos, int32_t rows, int32_t n, int32_t pitch) {
        auto y = out.template AllocTensor<T>();
        auto v = values.Get<float>();
        PipeBarrier<PIPE_V>();
        if constexpr (std::is_same<T, float>::value) Adds(y, v, 0.0f, rows * pitch);
        else Cast(y, v, RoundMode::CAST_RINT, rows * pitch);
        out.EnQue(y);
        auto ready = out.template DeQue<T>();
        uint32_t skip = rows == 1 ? 0 : static_cast<uint32_t>((inner - n) * sizeof(T));
        DataCopyExtParams transfer{static_cast<uint16_t>(rows), static_cast<uint32_t>(n * sizeof(T)), 0, skip, 0};
        DataCopyPad(yGm[pos], ready, transfer);
        out.FreeTensor(ready);
        PipeBarrier<PIPE_V>();
    }

    __aicore__ inline float Reduce(int32_t n, bool maximum) {
        auto res = stats.Get<float>();
        auto v = values.Get<float>();
        auto tmp = scratch.Get<float>();
        if (maximum) ReduceMax(res, v, tmp, n);
        else ReduceSum(res, v, tmp, n);
        SetFlag<HardEvent::V_S>(EVENT_ID0);
        WaitFlag<HardEvent::V_S>(EVENT_ID0);
        float f = res.GetValue(0);
        SetFlag<HardEvent::S_V>(EVENT_ID0);
        WaitFlag<HardEvent::S_V>(EVENT_ID0);
        return f;
    }

    __aicore__ inline void ShiftExp(float maxValue, int32_t n) {
        auto v = values.Get<float>();
        Adds(v, v, -maxValue, n);
        PipeBarrier<PIPE_V>();
        Exp(v, v, n);
        PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void Row(int64_t pos) {
        auto v = values.Get<float>();
        if (axis <= capacity) {
            int32_t n = static_cast<int32_t>(axis);
            Load(pos, 1, n, n);
            ShiftExp(Reduce(n, true), n);
            float inv = 1.0f / Reduce(n, false);
            Muls(v, v, inv, n);
            Store(pos, 1, n, n);
            return;
        }
        // A very long row spans multiple UB tiles. Share its max and denominator across tiles.
        float m = -3.402823466e38f;
        float sum = 0;
        for (int64_t k = 0; k < axis; k += capacity) {
            int32_t n = Count(axis - k, capacity);
            Load(pos + k, 1, n, n);
            float part = Reduce(n, true);
            if (part > m) m = part;
        }
        for (int64_t k = 0; k < axis; k += capacity) {
            int32_t n = Count(axis - k, capacity);
            Load(pos + k, 1, n, n);
            ShiftExp(m, n);
            sum += Reduce(n, false);
        }
        for (int64_t k = 0; k < axis; k += capacity) {
            int32_t n = Count(axis - k, capacity);
            Load(pos + k, 1, n, n);
            ShiftExp(m, n);
            Muls(v, v, 1.0f / sum, n);
            Store(pos + k, 1, n, n);
        }
    }

    // Process independent two-element rows together. Each lane gathers its partner.
    __aicore__ inline void Pairs() {
        auto offsets = indices.Get<uint32_t>();
        for (uint32_t i = 0; i < static_cast<uint32_t>(capacity); ++i)
            offsets.SetValue(i, (i ^ 1U) * sizeof(float));
        SetFlag<HardEvent::S_V>(EVENT_ID0);
        WaitFlag<HardEvent::S_V>(EVENT_ID0);
        auto v = values.Get<float>();
        auto peer = scratch.Get<float>();
        for (int64_t p = static_cast<int64_t>(GetBlockIdx()) * capacity; p < outer * 2;
             p += static_cast<int64_t>(GetBlockNum()) * capacity) {
            int32_t n = Count(outer * 2 - p, capacity);
            Load(p, 1, n, n);
            Gather(peer, v, offsets, 0U, n);
            PipeBarrier<PIPE_V>();
            Max(peer, peer, v, n);
            PipeBarrier<PIPE_V>();
            Sub(v, v, peer, n);
            PipeBarrier<PIPE_V>();
            Exp(v, v, n);
            PipeBarrier<PIPE_V>();
            Gather(peer, v, offsets, 0U, n);
            PipeBarrier<PIPE_V>();
            Add(peer, peer, v, n);
            PipeBarrier<PIPE_V>();
            Div(v, v, peer, n);
            Store(p, 1, n, n);
        }
    }

    // Each lane represents one inner column. Reduce across rows without a GM transpose.
    __aicore__ inline void Strip(int64_t pos, int32_t n, int32_t height) {
        constexpr int32_t align = 32 / sizeof(T);
        int32_t pitch = (n + align - 1) / align * align;
        auto v = values.Get<float>();
        auto m = stats.Get<float>();
        auto sum = m[128];
        Duplicate(m, -3.402823466e38f, n);
        Duplicate(sum, 0.0f, n);
        PipeBarrier<PIPE_V>();
        for (int phase = 0; phase < 3; ++phase) {
            for (int64_t k = 0; k < axis; k += height) {
                int32_t h = Count(axis - k, height);
                Load(pos + k * inner, h, n, pitch);
                for (int32_t j = 0; j < h; ++j) {
                    auto row = v[j * pitch];
                    if (phase == 0) Max(m, m, row, n);
                    else {
                        Sub(row, row, m, n);
                        PipeBarrier<PIPE_V>();
                        Exp(row, row, n);
                        PipeBarrier<PIPE_V>();
                        if (phase == 1) Add(sum, sum, row, n);
                        else Div(row, row, sum, n);
                    }
                    PipeBarrier<PIPE_V>();
                }
                if (phase == 2) Store(pos + k * inner, h, n, pitch);
            }
        }
    }

    TPipe pipe;
    TQue<QuePosition::VECIN, 1> in;
    TQue<QuePosition::VECOUT, 1> out;
    TBuf<QuePosition::VECCALC> values, scratch, stats, indices;
    GlobalTensor<T> xGm, yGm;
    int64_t outer, axis, inner;
    int32_t capacity;
};
} // namespace NsSoftmax
#endif
