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
        length_ = info->blockFactor;
        tile_ = info->ubFactor;
        const int64_t start = GetBlockIdx() * length_;
        x_.SetGlobalBuffer((__gm__ T*)x + start, length_);
        y_.SetGlobalBuffer((__gm__ T*)y + start, length_);
        pipe_.InitBuffer(qx_, 1, tile_ * sizeof(T));
        pipe_.InitBuffer(qy_, 1, tile_ * sizeof(T));
        pipe_.InitBuffer(value_, tile_ * sizeof(float));
        pipe_.InitBuffer(first_, tile_ * sizeof(float));
        pipe_.InitBuffer(second_, tile_ * sizeof(float));
    }
    __aicore__ inline void Process()
    {
        for (int64_t offset = 0; offset < length_; offset += tile_) {
            const int64_t n = length_ - offset < tile_ ? length_ - offset : tile_;
            auto input = qx_.AllocTensor<T>();
            DataCopy(input, x_[offset], n);
            qx_.EnQue(input); input = qx_.DeQue<T>();
            auto x = value_.Get<float>();
            auto a = first_.Get<float>();
            auto b = second_.Get<float>();
            if constexpr (sizeof(T) == 2) Cast(x, input, RoundMode::CAST_NONE, n);
            else Adds(x, input, 0.0f, n);
            Muls(a, x, -1.0f, n);
            Exp(b, a, n);
            Adds(a, b, 1.0f, n);
            Div(b, x, a, n);
            auto result = qy_.AllocTensor<T>();
            if constexpr (sizeof(T) == 2) Cast(result, b, RoundMode::CAST_RINT, n);
            else Adds(result, b, 0.0f, n);
            qy_.EnQue(result); qx_.FreeTensor(input);
            result = qy_.DeQue<T>();
            DataCopy(y_[offset], result, n);
            qy_.FreeTensor(result);
        }
    }
private:
    TPipe pipe_;
    TQue<QuePosition::VECIN, 1> qx_;
    TQue<QuePosition::VECOUT, 1> qy_;
    TBuf<QuePosition::VECCALC> value_, first_, second_;
    GlobalTensor<T> x_, y_;
    int64_t length_ = 0, tile_ = 0;
};
}
#endif
