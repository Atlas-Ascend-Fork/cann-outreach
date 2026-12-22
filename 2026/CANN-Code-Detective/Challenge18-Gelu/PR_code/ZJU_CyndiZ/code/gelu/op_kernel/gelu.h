#ifndef GELU_H
#define GELU_H
#include "kernel_operator.h"
#include "lib/math/tanh.h"
#include "kernel_tiling/kernel_tiling.h"
#include "gelu_tiling_data.h"
#include "gelu_tiling_key.h"
namespace NsGelu {
using namespace AscendC;
template <typename T> class Gelu {
public:
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, const GeluTilingData* data) {
        length = data->totalNum; tile = data->ubFactor;
        xGm.SetGlobalBuffer((__gm__ T*)x, length); yGm.SetGlobalBuffer((__gm__ T*)y, length);
        pipe.InitBuffer(inQ, 2, tile * sizeof(T)); pipe.InitBuffer(outQ, 2, tile * sizeof(T));
        pipe.InitBuffer(xBuf, tile * sizeof(float)); pipe.InitBuffer(pBuf, tile * sizeof(float));
        pipe.InitBuffer(tBuf, tile * sizeof(float)); pipe.InitBuffer(tmpBuf, tile * sizeof(float));
    }
    __aicore__ inline void Process() {
        for (int64_t off = 0; off < length; off += tile) {
            int64_t n = length - off < tile ? length - off : tile;
            auto in = inQ.AllocTensor<T>(); DataCopy(in, xGm[off], n); inQ.EnQue(in);
            in = inQ.DeQue<T>(); auto out = outQ.AllocTensor<T>();
            auto x = xBuf.Get<float>(); auto p = pBuf.Get<float>(); auto t = tBuf.Get<float>();
            if constexpr (sizeof(T) == sizeof(half)) { Cast(x, in, RoundMode::CAST_NONE, n); }
            else { Adds(x, in, 0.0f, n); }
            Mul(p, x, x, n); Muls(p, p, 0.044715f, n); Adds(p, p, 1.0f, n);
            Mul(p, p, x, n); Muls(p, p, 0.7978845608028654f, n);
            Tanh(t, p, tmpBuf.Get<uint8_t>(), n);
            Adds(t, t, 1.0f, n); Mul(t, t, x, n); Muls(t, t, 0.5f, n);
            if constexpr (sizeof(T) == sizeof(half)) { Cast(out, t, RoundMode::CAST_RINT, n); }
            else { Adds(out, t, 0.0f, n); }
            outQ.EnQue(out); inQ.FreeTensor(in); out = outQ.DeQue<T>();
            DataCopy(yGm[off], out, n); outQ.FreeTensor(out);
        }
    }
private:
    TPipe pipe; TQue<QuePosition::VECIN, 2> inQ; TQue<QuePosition::VECOUT, 2> outQ;
    TBuf<TPosition::VECCALC> xBuf, pBuf, tBuf, tmpBuf;
    GlobalTensor<T> xGm, yGm; int64_t length = 0, tile = 0;
};
}
#endif
