#ifndef SILU_H
#define SILU_H
#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "silu_tiling_data.h"
#include "silu_tiling_key.h"
namespace NsSilu {
using namespace AscendC;
template <typename T> class Silu {
public:
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, const SiluTilingData* info)
    {
        length = info->blockFactor;
        step = info->ubFactor;
        const int64_t base = GetBlockIdx() * length;
        gmX.SetGlobalBuffer((__gm__ T*)x + base, length);
        gmY.SetGlobalBuffer((__gm__ T*)y + base, length);
        pipe.InitBuffer(qInput, 1, step * sizeof(T));
        pipe.InitBuffer(qOutput, 1, step * sizeof(T));
        pipe.InitBuffer(original, step * sizeof(float));
        pipe.InitBuffer(tempA, step * sizeof(float));
        pipe.InitBuffer(tempB, step * sizeof(float));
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
        auto x = qInput.AllocTensor<T>();
        DataCopy(x, gmX[off], n);
        qInput.EnQue(x);
    }
    __aicore__ inline void Compute(int64_t n)
    {
        auto input = qInput.DeQue<T>();
        auto x = original.Get<float>();
        auto negative = tempA.Get<float>();
        auto exponential = tempB.Get<float>();
        if constexpr (sizeof(T) == 2) Cast(x, input, RoundMode::CAST_NONE, n);
        else Adds(x, input, 0.0f, n);
        Muls(negative, x, -1.0f, n);
        Exp(exponential, negative, n);
        Adds(negative, exponential, 1.0f, n);
        Div(exponential, x, negative, n);
        auto result = qOutput.AllocTensor<T>();
        if constexpr (sizeof(T) == 2) Cast(result, exponential, RoundMode::CAST_RINT, n);
        else Adds(result, exponential, 0.0f, n);
        qOutput.EnQue(result);
        qInput.FreeTensor(input);
    }
    __aicore__ inline void CopyOut(int64_t off, int64_t n)
    {
        auto result = qOutput.DeQue<T>();
        DataCopy(gmY[off], result, n);
        qOutput.FreeTensor(result);
    }
    TPipe pipe;
    TQue<QuePosition::VECIN, 1> qInput;
    TQue<QuePosition::VECOUT, 1> qOutput;
    TBuf<QuePosition::VECCALC> original, tempA, tempB;
    GlobalTensor<T> gmX, gmY;
    int64_t length = 0, step = 0;
};
}
#endif
