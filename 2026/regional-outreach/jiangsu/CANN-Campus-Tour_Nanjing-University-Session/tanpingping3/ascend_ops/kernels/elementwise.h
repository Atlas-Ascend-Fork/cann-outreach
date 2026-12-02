#pragma once
#include "kernel_operator.h"

namespace nd {
using namespace AscendC;
constexpr uint32_t tileSize = 1024;
enum class Op { Add, Relu, Atanh, InplaceRsqrt };

__aicore__ inline void InplaceRsqrt(LocalTensor<half> self, uint32_t count)
{
    Rsqrt(self, self, count);
}

template<Op op>
class Elementwise {
public:
    __aicore__ inline Elementwise() {}

    __aicore__ inline void Run(GM_ADDR x, GM_ADDR y, GM_ADDR out, uint64_t total)
    {
        xGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(x));
        outGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(out));
        pipe.InitBuffer(input, 1, tileSize * sizeof(half));
        pipe.InitBuffer(output, 1, tileSize * sizeof(half));
        if constexpr (op == Op::Add) {
            yGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(y));
            pipe.InitBuffer(second, 1, tileSize * sizeof(half));
        }
        if constexpr (op == Op::Atanh) {
            pipe.InitBuffer(scratch, 4 * tileSize * sizeof(float));
        }

        const uint64_t step = static_cast<uint64_t>(GetBlockNum()) * tileSize;
        for (uint64_t pos = static_cast<uint64_t>(GetBlockIdx()) * tileSize;
             pos < total; pos += step) {
            uint32_t n = total - pos < tileSize ? static_cast<uint32_t>(total - pos) : tileSize;
            DataCopyExtParams span{1, static_cast<uint32_t>(n * sizeof(half)), 0, 0, 0};
            Load(input, xGm[pos], span);
            if constexpr (op == Op::Add) {
                Load(second, yGm[pos], span);
            }
            auto a = input.DeQue<half>();
            auto result = output.AllocTensor<half>();
            if constexpr (op == Op::Add) {
                auto b = second.DeQue<half>();
                Add(result, a, b, n);
                second.FreeTensor(b);
            } else if constexpr (op == Op::Relu) {
                Relu(result, a, n);
            } else if constexpr (op == Op::InplaceRsqrt) {
                InplaceRsqrt(a, n);
                PipeBarrier<PIPE_V>();
                // DataCopy between UB tensors transfers whole 32-byte blocks.
                DataCopy(result, a, (n + 15u) / 16u * 16u);
            } else {
                ComputeAtanh(result, a, n);
            }
            output.EnQue(result);
            input.FreeTensor(a);
            auto ready = output.DeQue<half>();
            DataCopyPad(outGm[pos], ready, span);
            output.FreeTensor(ready);
        }
    }

private:
    __aicore__ inline void Load(TQue<QuePosition::VECIN, 1>& queue,
                                GlobalTensor<half> source, const DataCopyExtParams& span)
    {
        auto data = queue.AllocTensor<half>();
        DataCopyPad(data, source, span, DataCopyPadExtParams<half>{false, 0, 0, 0});
        queue.EnQue(data);
    }

    __aicore__ inline void ComputeAtanh(LocalTensor<half> dst, LocalTensor<half> src, uint32_t n)
    {
        auto x = scratch.Get<float>();
        auto t = x[tileSize];
        auto num = x[2 * tileSize];
        auto den = x[3 * tileSize];
        Cast(x, src, RoundMode::CAST_NONE, n);
        PipeBarrier<PIPE_V>();
        Abs(t, x, n);
        PipeBarrier<PIPE_V>();
        // atanh(x) = x * atanh(t) / t. Flooring |x| at 2^-8 avoids
        // cancellation near zero with relative approximation error below 6e-6.
        Maxs(t, t, 1.0f / 256.0f, n);
        PipeBarrier<PIPE_V>();
        Adds(num, t, 1.0f, n);
        Muls(den, t, -1.0f, n);
        PipeBarrier<PIPE_V>();
        Adds(den, den, 1.0f, n);
        PipeBarrier<PIPE_V>();
        Div(num, num, den, n);
        PipeBarrier<PIPE_V>();
        Ln(num, num, n);
        PipeBarrier<PIPE_V>();
        Muls(num, num, 0.5f, n);
        PipeBarrier<PIPE_V>();
        Div(num, num, t, n);
        PipeBarrier<PIPE_V>();
        Mul(num, x, num, n);
        PipeBarrier<PIPE_V>();
        Cast(dst, num, RoundMode::CAST_RINT, n);
    }

    TPipe pipe;
    TQue<QuePosition::VECIN, 1> input, second;
    TQue<QuePosition::VECOUT, 1> output;
    TBuf<QuePosition::VECCALC> scratch;
    GlobalTensor<half> xGm, yGm, outGm;
};
}
