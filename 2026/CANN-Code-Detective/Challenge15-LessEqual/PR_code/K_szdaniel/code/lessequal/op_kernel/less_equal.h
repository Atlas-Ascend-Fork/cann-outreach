#ifndef LESSEQUAL_H
#define LESSEQUAL_H
#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "less_equal_tiling_data.h"
#include "less_equal_tiling_key.h"
namespace NsLessEqual {
using namespace AscendC;
template <typename T> class LessEqual {
public:
    __aicore__ inline void Init(GM_ADDR x1, GM_ADDR x2, GM_ADDR y, const LessEqualTilingData* info)
    {
        length = info->blockFactor;
        step = info->ubFactor;
        const int64_t offset = GetBlockIdx() * length;
        gmA.SetGlobalBuffer((__gm__ T*)x1 + offset, length);
        gmB.SetGlobalBuffer((__gm__ T*)x2 + offset, length);
        gmY.SetGlobalBuffer((__gm__ uint8_t*)y + offset, length);
        pipe.InitBuffer(reserved, 8192);
        pipe.InitBuffer(qA, 1, step * sizeof(T));
        pipe.InitBuffer(qB, 1, step * sizeof(T));
        pipe.InitBuffer(qY, 1, step);
        pipe.InitBuffer(pred, step / 8);
        pipe.InitBuffer(ones, step * sizeof(T));
        pipe.InitBuffer(choices, step * sizeof(T));
        if constexpr (sizeof(T) == 4) pipe.InitBuffer(halfChoices, step * sizeof(half));
    }
    __aicore__ inline void Process()
    {
        for (int64_t off = 0; off < length; off += step) {
            int64_t n = length - off < step ? length - off : step;
            CopyIn(off, n); Compute(n); CopyOut(off, n);
        }
    }
private:
    __aicore__ inline void CopyIn(int64_t off, int64_t n)
    {
        auto a = qA.AllocTensor<T>(); auto b = qB.AllocTensor<T>();
        DataCopy(a, gmA[off], n); DataCopy(b, gmB[off], n);
        qA.EnQue(a); qB.EnQue(b);
    }
    __aicore__ inline void Compute(int64_t n)
    {
        auto a = qA.DeQue<T>(); auto b = qB.DeQue<T>();
        auto mask = pred.Get<uint8_t>(); auto one = ones.Get<T>(); auto choice = choices.Get<T>();
        Compare(mask, a, b, CMPMODE::LE, n);
        Duplicate(one, static_cast<T>(1), n);
        Select(choice, mask, one, static_cast<T>(0), SELMODE::VSEL_TENSOR_SCALAR_MODE, n);
        auto result = qY.AllocTensor<uint8_t>();
        if constexpr (sizeof(T) == 4) {
            auto intermediate = halfChoices.Get<half>();
            Cast(intermediate, choice, RoundMode::CAST_RINT, n);
            Cast(result, intermediate, RoundMode::CAST_RINT, n);
        } else {
            Cast(result, choice, RoundMode::CAST_RINT, n);
        }
        qY.EnQue(result); qA.FreeTensor(a); qB.FreeTensor(b);
    }
    __aicore__ inline void CopyOut(int64_t off, int64_t n)
    {
        auto result = qY.DeQue<uint8_t>();
        DataCopy(gmY[off], result, n);
        qY.FreeTensor(result);
    }
    TPipe pipe;
    TBuf<QuePosition::VECCALC> reserved, pred, ones, choices, halfChoices;
    TQue<QuePosition::VECIN, 1> qA, qB;
    TQue<QuePosition::VECOUT, 1> qY;
    GlobalTensor<T> gmA, gmB;
    GlobalTensor<uint8_t> gmY;
    int64_t length = 0, step = 0;
};
}
#endif
