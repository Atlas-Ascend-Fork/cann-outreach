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
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, const GeluTilingData* info)
    {
        length_ = info->blockFactor;
        tile_ = info->ubFactor;
        const int64_t base = GetBlockIdx() * length_;
        x_.SetGlobalBuffer((__gm__ T*)x + base, length_);
        y_.SetGlobalBuffer((__gm__ T*)y + base, length_);
        pipe_.InitBuffer(qx_, 1, tile_ * sizeof(T));
        pipe_.InitBuffer(qy_, 1, tile_ * sizeof(T));
        pipe_.InitBuffer(value_, tile_ * sizeof(float));
        pipe_.InitBuffer(first_, tile_ * sizeof(float));
        pipe_.InitBuffer(second_, tile_ * sizeof(float));
        pipe_.InitBuffer(tanhScratch_, 32768);
    }
    __aicore__ inline void Process()
    {
        for (int64_t off = 0; off < length_; off += tile_) {
            const int64_t n = length_ - off < tile_ ? length_ - off : tile_;
            auto input = qx_.AllocTensor<T>();
            DataCopy(input, x_[off], n);
            qx_.EnQue(input); input = qx_.DeQue<T>();
            auto x = value_.Get<float>();
            auto a = first_.Get<float>();
            auto b = second_.Get<float>();
            auto tmp = tanhScratch_.Get<uint8_t>();
            if constexpr (sizeof(T) == 2) Cast(x, input, RoundMode::CAST_NONE, n);
            else Adds(x, input, 0.0f, n);
            Mul(a, x, x, n);
            Mul(b, a, x, n);
            Muls(a, b, 0.044715f, n);
            Add(b, x, a, n);
            Muls(a, b, 0.7978845608f, n);
            Tanh(b, a, tmp, n);
            Adds(a, b, 1.0f, n);
            Mul(b, x, a, n);
            Muls(a, b, 0.5f, n);
            auto result = qy_.AllocTensor<T>();
            if constexpr (sizeof(T) == 2) Cast(result, a, RoundMode::CAST_RINT, n);
            else Adds(result, a, 0.0f, n);
            qy_.EnQue(result); qx_.FreeTensor(input);
            result = qy_.DeQue<T>();
            DataCopy(y_[off], result, n);
            qy_.FreeTensor(result);
        }
    }
private:
    TPipe pipe_;
    TQue<QuePosition::VECIN, 1> qx_;
    TQue<QuePosition::VECOUT, 1> qy_;
    TBuf<QuePosition::VECCALC> value_, first_, second_, tanhScratch_;
    GlobalTensor<T> x_, y_;
    int64_t length_ = 0, tile_ = 0;
};
}
#endif
