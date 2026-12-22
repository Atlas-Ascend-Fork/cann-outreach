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
                                const AddcmulTilingData* data)
    {
        chunk_ = data->blockFactor;
        tile_ = data->ubFactor;
        scale_ = data->value;
        const int64_t start = GetBlockIdx() * chunk_;
        input_.SetGlobalBuffer((__gm__ T*)input + start, chunk_);
        x1_.SetGlobalBuffer((__gm__ T*)x1 + start, chunk_);
        x2_.SetGlobalBuffer((__gm__ T*)x2 + start, chunk_);
        output_.SetGlobalBuffer((__gm__ T*)y + start, chunk_);
        pipe_.InitBuffer(in0_, 1, tile_ * sizeof(T));
        pipe_.InitBuffer(in1_, 1, tile_ * sizeof(T));
        pipe_.InitBuffer(in2_, 1, tile_ * sizeof(T));
        pipe_.InitBuffer(out_, 1, tile_ * sizeof(T));
        if constexpr (sizeof(T) == 2) {
            pipe_.InitBuffer(f0_, tile_ * sizeof(float));
            pipe_.InitBuffer(f1_, tile_ * sizeof(float));
            pipe_.InitBuffer(f2_, tile_ * sizeof(float));
        }
    }
    __aicore__ inline void Process()
    {
        for (int64_t pos = 0; pos < chunk_; pos += tile_) {
            const int64_t count = chunk_ - pos < tile_ ? chunk_ - pos : tile_;
            auto a = in0_.AllocTensor<T>();
            auto b = in1_.AllocTensor<T>();
            auto c = in2_.AllocTensor<T>();
            DataCopy(a, input_[pos], count);
            DataCopy(b, x1_[pos], count);
            DataCopy(c, x2_[pos], count);
            in0_.EnQue(a); in1_.EnQue(b); in2_.EnQue(c);
            a = in0_.DeQue<T>(); b = in1_.DeQue<T>(); c = in2_.DeQue<T>();
            auto result = out_.AllocTensor<T>();
            if constexpr (sizeof(T) == 2) {
                auto fa = f0_.Get<float>();
                auto fb = f1_.Get<float>();
                auto fc = f2_.Get<float>();
                Cast(fa, a, RoundMode::CAST_NONE, count);
                Cast(fb, b, RoundMode::CAST_NONE, count);
                Cast(fc, c, RoundMode::CAST_NONE, count);
                Mul(fb, fb, fc, count);
                Muls(fb, fb, scale_, count);
                Add(fa, fa, fb, count);
                Cast(result, fa, RoundMode::CAST_RINT, count);
            } else {
                Mul(b, b, c, count);
                Muls(b, b, scale_, count);
                Add(result, a, b, count);
            }
            out_.EnQue(result);
            in0_.FreeTensor(a); in1_.FreeTensor(b); in2_.FreeTensor(c);
            result = out_.DeQue<T>();
            DataCopy(output_[pos], result, count);
            out_.FreeTensor(result);
        }
    }
private:
    TPipe pipe_;
    TQue<QuePosition::VECIN, 1> in0_, in1_, in2_;
    TQue<QuePosition::VECOUT, 1> out_;
    TBuf<QuePosition::VECCALC> f0_, f1_, f2_;
    GlobalTensor<T> input_, x1_, x2_, output_;
    int64_t chunk_ = 0, tile_ = 0;
    float scale_ = 1.0f;
};
}
#endif
