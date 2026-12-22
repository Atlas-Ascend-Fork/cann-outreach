#ifndef ADDCMUL_H
#define ADDCMUL_H
#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "addcmul_tiling_data.h"
#include "addcmul_tiling_key.h"
namespace NsAddcmul {
using namespace AscendC;
template <typename T> class Addcmul {
public:
    __aicore__ inline void Init(GM_ADDR input, GM_ADDR x1, GM_ADDR x2, GM_ADDR y,
                                const AddcmulTilingData* info)
    {
        length = info->blockFactor;
        step = info->ubFactor;
        factor = info->value;
        const int64_t base = GetBlockIdx() * length;
        gmInput.SetGlobalBuffer((__gm__ T*)input + base, length);
        gmX1.SetGlobalBuffer((__gm__ T*)x1 + base, length);
        gmX2.SetGlobalBuffer((__gm__ T*)x2 + base, length);
        gmY.SetGlobalBuffer((__gm__ T*)y + base, length);
        pipe.InitBuffer(qInput, 1, step * sizeof(T));
        pipe.InitBuffer(qX1, 1, step * sizeof(T));
        pipe.InitBuffer(qX2, 1, step * sizeof(T));
        pipe.InitBuffer(qY, 1, step * sizeof(T));
        if constexpr (sizeof(T) == 2) {
            pipe.InitBuffer(tInput, step * sizeof(float));
            pipe.InitBuffer(tX1, step * sizeof(float));
            pipe.InitBuffer(tX2, step * sizeof(float));
        }
    }
    __aicore__ inline void Process()
    {
        for (int64_t off = 0; off < length; off += step) {
            int64_t n = (length - off < step) ? length - off : step;
            CopyIn(off, n);
            Compute(n);
            CopyOut(off, n);
        }
    }
private:
    __aicore__ inline void CopyIn(int64_t off, int64_t n)
    {
        LocalTensor<T> x = qInput.AllocTensor<T>();
        LocalTensor<T> a = qX1.AllocTensor<T>();
        LocalTensor<T> b = qX2.AllocTensor<T>();
        DataCopy(x, gmInput[off], n);
        DataCopy(a, gmX1[off], n);
        DataCopy(b, gmX2[off], n);
        qInput.EnQue(x); qX1.EnQue(a); qX2.EnQue(b);
    }
    __aicore__ inline void Compute(int64_t n)
    {
        LocalTensor<T> x = qInput.DeQue<T>();
        LocalTensor<T> a = qX1.DeQue<T>();
        LocalTensor<T> b = qX2.DeQue<T>();
        LocalTensor<T> y = qY.AllocTensor<T>();
        if constexpr (sizeof(T) == 2) {
            LocalTensor<float> xf = tInput.Get<float>();
            LocalTensor<float> af = tX1.Get<float>();
            LocalTensor<float> bf = tX2.Get<float>();
            Cast(xf, x, RoundMode::CAST_NONE, n);
            Cast(af, a, RoundMode::CAST_NONE, n);
            Cast(bf, b, RoundMode::CAST_NONE, n);
            Muls(af, af, factor, n);
            Mul(af, af, bf, n);
            Add(xf, xf, af, n);
            Cast(y, xf, RoundMode::CAST_RINT, n);
        } else {
            Muls(a, a, factor, n);
            Mul(a, a, b, n);
            Add(y, x, a, n);
        }
        qY.EnQue(y);
        qInput.FreeTensor(x); qX1.FreeTensor(a); qX2.FreeTensor(b);
    }
    __aicore__ inline void CopyOut(int64_t off, int64_t n)
    {
        LocalTensor<T> y = qY.DeQue<T>();
        DataCopy(gmY[off], y, n);
        qY.FreeTensor(y);
    }
    TPipe pipe;
    TQue<QuePosition::VECIN, 1> qInput, qX1, qX2;
    TQue<QuePosition::VECOUT, 1> qY;
    TBuf<QuePosition::VECCALC> tInput, tX1, tX2;
    GlobalTensor<T> gmInput, gmX1, gmX2, gmY;
    int64_t length = 0, step = 0;
    float factor = 1.0f;
};
}
#endif
