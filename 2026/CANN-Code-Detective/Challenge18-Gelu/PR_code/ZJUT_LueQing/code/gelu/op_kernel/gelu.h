#pragma once
#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "gelu_tiling_data.h"
#include "gelu_tiling_key.h"

namespace NsGelu {
using namespace AscendC;

template<class T>
class Gelu {
    GlobalTensor<T> input, output;
    uint32_t length;
    static constexpr uint32_t N = 2048;
    static constexpr uint32_t stride = N * sizeof(float);

    template<uint32_t fixed>
    __aicore__ inline void Tile(uint32_t offset, uint32_t dynamicCount = 0) {
        const uint32_t count = fixed ? fixed : dynamicCount;
        LocalTensor<T> src(TPosition::VECIN, 0, N);
        LocalTensor<T> dst(TPosition::VECOUT, stride, N);
        LocalTensor<float> x(TPosition::VECCALC, 2 * stride, N);
        LocalTensor<float> p(TPosition::VECCALC, 3 * stride, N);
        DataCopy(src, input[offset], count);
        SetFlag<HardEvent::MTE2_V>(0);
        WaitFlag<HardEvent::MTE2_V>(0);
        if constexpr (sizeof(T) == 2) {
            Cast(x, src, RoundMode::CAST_NONE, count);
            PipeBarrier<PIPE_V>();
        } else {
            x = src;
        }
        // GELU = x / (1 + exp(x * (a * x^2 + b))).
        Mul(p, x, x, count);
        PipeBarrier<PIPE_V>();
        Muls(p, p, -0.07135481627f, count);
        PipeBarrier<PIPE_V>();
        Adds(p, p, -1.5957691216f, count);
        PipeBarrier<PIPE_V>();
        Mul(p, p, x, count);
        PipeBarrier<PIPE_V>();
        Exp(p, p, count);
        PipeBarrier<PIPE_V>();
        Adds(p, p, 1.0f, count);
        PipeBarrier<PIPE_V>();
        if constexpr (sizeof(T) == 2) {
            Div(p, x, p, count);
            PipeBarrier<PIPE_V>();
            Cast(dst, p, RoundMode::CAST_RINT, count);
        } else {
            Div(dst, x, p, count);
        }
        SetFlag<HardEvent::V_MTE3>(0);
        WaitFlag<HardEvent::V_MTE3>(0);
        DataCopy(output[offset], dst, count);
    }
public:
    __aicore__ inline Gelu() {}
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, const GeluTilingData* d) {
        InitSocState();
        const uint32_t start = GetBlockIdx() * d->blockFactor;
        const int64_t left = d->totalNum - start;
        length = left < d->blockFactor ? left : d->blockFactor;
        input.SetGlobalBuffer((__gm__ T*)x + start, length);
        output.SetGlobalBuffer((__gm__ T*)y + start, length);
    }
    __aicore__ inline void Process() {
        if (length == N) {
            Tile<N>(0);
            return;
        }
        for (uint32_t i = 0; i < length; i += N) {
            if (i) PipeBarrier<PIPE_ALL>();
            const uint32_t remaining = length - i;
            Tile<0>(i, remaining < N ? remaining : N);
        }
    }
};
} // namespace NsGelu

