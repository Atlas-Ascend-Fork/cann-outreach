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
                               const AddcmulTilingData* t) {
        length = t->blockFactor;
        tile = t->ubFactor;
        value = t->value;
        const int64_t offset = static_cast<int64_t>(GetBlockIdx()) * length;
        gm0.SetGlobalBuffer((__gm__ T*)input + offset, length);
        gm1.SetGlobalBuffer((__gm__ T*)x1 + offset, length);
        gm2.SetGlobalBuffer((__gm__ T*)x2 + offset, length);
        gmY.SetGlobalBuffer((__gm__ T*)y + offset, length);
        pipe.InitBuffer(q0, 2, tile * sizeof(T));
        pipe.InitBuffer(q1, 2, tile * sizeof(T));
        pipe.InitBuffer(q2, 2, tile * sizeof(T));
        pipe.InitBuffer(qY, 2, tile * sizeof(T));
        pipe.InitBuffer(work, 4 * tile * sizeof(float));
    }
    __aicore__ inline void Process() {
        // Host contract: length > 0, tile == 256, length % tile == 0.
        // Host rejects unaligned totals and chooses a divisor for the core count.
        // Each copy stays within this core; all cores exactly cover totalNum.
        for (int64_t offset = 0; offset < length; offset += tile) {
            auto i = q0.AllocTensor<T>();
            auto a = q1.AllocTensor<T>();
            auto b = q2.AllocTensor<T>();
            DataCopy(i, gm0[offset], tile);
            DataCopy(a, gm1[offset], tile);
            DataCopy(b, gm2[offset], tile);
            q0.EnQue(i); q1.EnQue(a); q2.EnQue(b);
            i = q0.DeQue<T>(); a = q1.DeQue<T>(); b = q2.DeQue<T>();
            auto out = qY.AllocTensor<T>();
            auto wi = work.Get<float>();
            auto wa = wi[tile]; auto wb = wi[2 * tile]; auto wv = wi[3 * tile];
            // Keep FP16 intermediates in FP32; round only the final result.
            if constexpr (sizeof(T) == sizeof(half)) {
                Cast(wi, i, RoundMode::CAST_NONE, tile);
                Cast(wa, a, RoundMode::CAST_NONE, tile);
                Cast(wb, b, RoundMode::CAST_NONE, tile);
            } else {
                DataCopy(wi, i, tile); DataCopy(wa, a, tile); DataCopy(wb, b, tile);
            }
            Duplicate(wv, value, tile);
            Mul(wa, wa, wb, tile);
            Mul(wa, wa, wv, tile);
            Add(wa, wi, wa, tile);
            if constexpr (sizeof(T) == sizeof(half)) Cast(out, wa, RoundMode::CAST_RINT, tile);
            else DataCopy(out, wa, tile);
            q0.FreeTensor(i); q1.FreeTensor(a); q2.FreeTensor(b);
            qY.EnQue(out); out = qY.DeQue<T>();
            DataCopy(gmY[offset], out, tile);
            qY.FreeTensor(out);
        }
    }
private:
    TPipe pipe;
    TQue<QuePosition::VECIN, 2> q0, q1, q2;
    TQue<QuePosition::VECOUT, 2> qY;
    TBuf<TPosition::VECCALC> work;
    GlobalTensor<T> gm0, gm1, gm2, gmY;
    int64_t length = 0, tile = 0;
    float value = 1.0f;
};
}
#endif
