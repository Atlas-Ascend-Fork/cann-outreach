#ifndef GELU_H
#define GELU_H
#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "lib/math/tanh.h"
#include "gelu_tiling_data.h"
#include "gelu_tiling_key.h"
namespace NsGelu {
using namespace AscendC;
template <typename T> class Gelu {
public:
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, const GeluTilingData* info) {
        length = info->blockFactor; step = info->ubFactor;
        const int64_t base = GetBlockIdx() * length;
        gmX.SetGlobalBuffer((__gm__ T*)x + base, length);
        gmY.SetGlobalBuffer((__gm__ T*)y + base, length);
        pipe.InitBuffer(qInput, 1, step * sizeof(T));
        pipe.InitBuffer(qOutput, 1, step * sizeof(T));
        pipe.InitBuffer(original, step * sizeof(float));
        pipe.InitBuffer(tempA, step * sizeof(float));
        pipe.InitBuffer(tempB, step * sizeof(float));
        pipe.InitBuffer(tanhScratch, 32768);
    }
    __aicore__ inline void Process() {
        for (int64_t off = 0; off < length; off += step) {
            const int64_t n = length - off < step ? length - off : step;
            CopyIn(off, n); Compute(n); CopyOut(off, n);
        }
    }
private:
    __aicore__ inline void CopyIn(int64_t off, int64_t n) {
        auto input = qInput.AllocTensor<T>(); DataCopy(input, gmX[off], n); qInput.EnQue(input);
    }
    __aicore__ inline void Compute(int64_t n) {
        auto input = qInput.DeQue<T>();
        auto x = original.Get<float>(); auto a = tempA.Get<float>(); auto b = tempB.Get<float>();
        auto scratch = tanhScratch.Get<uint8_t>();
        if constexpr (sizeof(T) == 2) Cast(x, input, RoundMode::CAST_NONE, n);
        else Adds(x, input, 0.0f, n);
        Mul(a, x, x, n); Muls(b, a, 0.044715f, n); Adds(a, b, 1.0f, n);
        Mul(b, x, a, n); Muls(a, b, 0.7978845608f, n); Tanh(b, a, scratch, n);
        Adds(a, b, 1.0f, n); Mul(b, a, x, n); Muls(a, b, 0.5f, n);
        auto result = qOutput.AllocTensor<T>();
        if constexpr (sizeof(T) == 2) Cast(result, a, RoundMode::CAST_RINT, n);
        else Adds(result, a, 0.0f, n);
        qOutput.EnQue(result); qInput.FreeTensor(input);
    }
    __aicore__ inline void CopyOut(int64_t off, int64_t n) {
        auto result = qOutput.DeQue<T>(); DataCopy(gmY[off], result, n); qOutput.FreeTensor(result);
    }
    TPipe pipe;
    TQue<QuePosition::VECIN, 1> qInput;
    TQue<QuePosition::VECOUT, 1> qOutput;
    TBuf<QuePosition::VECCALC> original, tempA, tempB, tanhScratch;
    GlobalTensor<T> gmX, gmY;
    int64_t length = 0, step = 0;
};
}
#endif
