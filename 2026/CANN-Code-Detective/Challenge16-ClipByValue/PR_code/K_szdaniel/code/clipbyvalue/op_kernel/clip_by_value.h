#ifndef CLIP_BY_VALUE_H
#define CLIP_BY_VALUE_H
#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "clip_by_value_tiling_data.h"
#include "clip_by_value_tiling_key.h"
namespace NsClipByValue {
using namespace AscendC;
template <typename T> class ClipByValue {
public:
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR lower, GM_ADDR upper, GM_ADDR y,
                                const ClipByValueTilingData* info)
    {
        length = info->blockFactor;
        step = info->ubFactor;
        const int64_t base = GetBlockIdx() * length;
        gmX.SetGlobalBuffer((__gm__ T*)x + base, length);
        gmLower.SetGlobalBuffer((__gm__ T*)lower + base, length);
        gmUpper.SetGlobalBuffer((__gm__ T*)upper + base, length);
        gmY.SetGlobalBuffer((__gm__ T*)y + base, length);
        pipe.InitBuffer(qX, 1, step * sizeof(T));
        pipe.InitBuffer(qLower, 1, step * sizeof(T));
        pipe.InitBuffer(qUpper, 1, step * sizeof(T));
        pipe.InitBuffer(qY, 1, step * sizeof(T));
    }
    __aicore__ inline void Process()
    {
        for (int64_t off = 0; off < length; off += step) {
            const int64_t n = length - off < step ? length - off : step;
            CopyIn(off, n); Compute(n); CopyOut(off, n);
        }
    }
private:
    __aicore__ inline void CopyIn(int64_t off, int64_t n)
    {
        auto x = qX.AllocTensor<T>();
        auto lo = qLower.AllocTensor<T>();
        auto hi = qUpper.AllocTensor<T>();
        DataCopy(x, gmX[off], n); DataCopy(lo, gmLower[off], n); DataCopy(hi, gmUpper[off], n);
        qX.EnQue(x); qLower.EnQue(lo); qUpper.EnQue(hi);
    }
    __aicore__ inline void Compute(int64_t n)
    {
        auto x = qX.DeQue<T>(); auto lo = qLower.DeQue<T>(); auto hi = qUpper.DeQue<T>();
        auto result = qY.AllocTensor<T>();
        Min(result, x, hi, n); Max(result, result, lo, n);
        qY.EnQue(result);
        qX.FreeTensor(x); qLower.FreeTensor(lo); qUpper.FreeTensor(hi);
    }
    __aicore__ inline void CopyOut(int64_t off, int64_t n)
    {
        auto result = qY.DeQue<T>();
        DataCopy(gmY[off], result, n);
        qY.FreeTensor(result);
    }
    TPipe pipe;
    TQue<QuePosition::VECIN, 1> qX, qLower, qUpper;
    TQue<QuePosition::VECOUT, 1> qY;
    GlobalTensor<T> gmX, gmLower, gmUpper, gmY;
    int64_t length = 0, step = 0;
};
}
#endif
