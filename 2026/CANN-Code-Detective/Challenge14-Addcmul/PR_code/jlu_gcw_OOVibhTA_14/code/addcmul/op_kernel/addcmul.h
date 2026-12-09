#ifndef ADDCMUL_H
#define ADDCMUL_H
#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "addcmul_tiling_data.h"
#include "addcmul_tiling_key.h"

namespace NsAddcmul {
using namespace AscendC;

template <typename T>
class Addcmul {
public:
    __aicore__ inline void Init(GM_ADDR input, GM_ADDR x1, GM_ADDR x2, GM_ADDR y, const AddcmulTilingData* data)
    {
        const int64_t start = GetBlockIdx() * data->blockFactor;
        const int64_t left = data->totalNum - start;
        length = left < data->blockFactor ? left : data->blockFactor;
        if (length <= 0) return;
        tile = data->ubFactor < 1024 ? data->ubFactor : 1024;
        scalar = data->value;
        gm0.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(input) + start, length);
        gm1.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x1) + start, length);
        gm2.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x2) + start, length);
        dst.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(y) + start, length);
        pipe.InitBuffer(q0, 1, tile * sizeof(T));
        pipe.InitBuffer(q1, 1, tile * sizeof(T));
        pipe.InitBuffer(q2, 1, tile * sizeof(T));
        pipe.InitBuffer(qOut, 1, tile * sizeof(T));
        if constexpr (sizeof(T) == sizeof(half)) {
            pipe.InitBuffer(scratch, 3 * tile * sizeof(float));
        }
    }

    __aicore__ inline void Process()
    {
        for (int64_t pos = 0; pos < length; pos += tile) {
            const uint32_t n = length - pos < tile ? length - pos : tile;
            Load(q0, gm0, pos, n);
            Load(q1, gm1, pos, n);
            Load(q2, gm2, pos, n);
            auto v0 = q0.DeQue<T>();
            auto v1 = q1.DeQue<T>();
            auto v2 = q2.DeQue<T>();
            auto out = qOut.AllocTensor<T>();
            if constexpr (sizeof(T) == sizeof(half)) {
                auto work = scratch.Get<float>();
                auto f0 = work[0 * tile];
                Cast(f0, v0, RoundMode::CAST_NONE, n);
                auto f1 = work[1 * tile];
                Cast(f1, v1, RoundMode::CAST_NONE, n);
                auto f2 = work[2 * tile];
                Cast(f2, v2, RoundMode::CAST_NONE, n);
                PipeBarrier<PIPE_V>();
                Mul(f1, f1, f2, n);
                PipeBarrier<PIPE_V>();
                Muls(f1, f1, scalar, n);
                PipeBarrier<PIPE_V>();
                Add(f0, f0, f1, n);
                PipeBarrier<PIPE_V>();
                Cast(out, f0, RoundMode::CAST_RINT, n);
            } else {
                Mul(out, v1, v2, n);
                PipeBarrier<PIPE_V>();
                Muls(out, out, scalar, n);
                PipeBarrier<PIPE_V>();
                Add(out, v0, out, n);
            }
            q0.FreeTensor(v0);
            q1.FreeTensor(v1);
            q2.FreeTensor(v2);
            qOut.EnQue(out);
            auto ready = qOut.DeQue<T>();
            DataCopyExtParams copy{1, static_cast<uint32_t>(n * sizeof(T)), 0, 0, 0};
            DataCopyPad(dst[pos], ready, copy);
            qOut.FreeTensor(ready);
        }
    }

private:
    __aicore__ inline void Load(TQue<QuePosition::VECIN, 1>& queue, GlobalTensor<T>& gm, int64_t pos, uint32_t n)
    {
        auto local = queue.AllocTensor<T>();
        DataCopyExtParams copy{1, static_cast<uint32_t>(n * sizeof(T)), 0, 0, 0};
        DataCopyPadExtParams<T> pad{false, 0, 0, 0};
        DataCopyPad(local, gm[pos], copy, pad);
        queue.EnQue(local);
    }

    TPipe pipe;
    TQue<QuePosition::VECIN, 1> q0, q1, q2;
    TQue<QuePosition::VECOUT, 1> qOut;
    TBuf<QuePosition::VECCALC> scratch;
    GlobalTensor<T> gm0, gm1, gm2, dst;
    int64_t length = 0;
    uint32_t tile = 0;
    float scalar = 1.0F;
};
} // namespace NsAddcmul
#endif
