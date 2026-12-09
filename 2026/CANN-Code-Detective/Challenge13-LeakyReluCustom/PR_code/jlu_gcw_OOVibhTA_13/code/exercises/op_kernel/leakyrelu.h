#ifndef LEAKYRELU_H
#define LEAKYRELU_H
#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "leakyrelu_tiling_data.h"
#include "leakyrelu_tiling_key.h"

namespace NsLeakyrelu {
using namespace AscendC;

template <typename T>
class Leakyrelu {
public:
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, const LeakyreluTilingData* data)
    {
        const int64_t start = GetBlockIdx() * data->blockFactor;
        const int64_t left = data->totalNum - start;
        length = left < data->blockFactor ? left : data->blockFactor;
        if (length <= 0) return;
        tile = data->ubFactor < 1024 ? data->ubFactor : 1024;
        scalar = data->negativeSlope;
        gm0.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x) + start, length);
        dst.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(y) + start, length);
        pipe.InitBuffer(q0, 1, tile * sizeof(T));
        pipe.InitBuffer(qOut, 1, tile * sizeof(T));
        if constexpr (sizeof(T) == sizeof(half)) {
            pipe.InitBuffer(scratch, 1 * tile * sizeof(float));
        }
    }

    __aicore__ inline void Process()
    {
        for (int64_t pos = 0; pos < length; pos += tile) {
            const uint32_t n = length - pos < tile ? length - pos : tile;
            Load(q0, gm0, pos, n);
            auto v0 = q0.DeQue<T>();
            auto out = qOut.AllocTensor<T>();
            if constexpr (sizeof(T) == sizeof(half)) {
                auto work = scratch.Get<float>();
                auto f0 = work[0 * tile];
                Cast(f0, v0, RoundMode::CAST_NONE, n);
                PipeBarrier<PIPE_V>();
                LeakyRelu(f0, f0, scalar, n);
                PipeBarrier<PIPE_V>();
                Cast(out, f0, RoundMode::CAST_RINT, n);
            } else {
                LeakyRelu(out, v0, scalar, n);
            }
            q0.FreeTensor(v0);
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
    TQue<QuePosition::VECIN, 1> q0;
    TQue<QuePosition::VECOUT, 1> qOut;
    TBuf<QuePosition::VECCALC> scratch;
    GlobalTensor<T> gm0, dst;
    int64_t length = 0;
    uint32_t tile = 0;
    float scalar = 0.01F;
};
} // namespace NsLeakyrelu
#endif
