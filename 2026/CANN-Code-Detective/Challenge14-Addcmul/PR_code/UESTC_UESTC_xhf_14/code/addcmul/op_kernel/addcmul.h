#ifndef ADDCMUL_H
#define ADDCMUL_H
#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "addcmul_tiling_data.h"
#include "addcmul_tiling_key.h"
namespace NsAddcmul {
using namespace AscendC;
constexpr int32_t BUFFER_NUM = 2;
template <typename T> class Addcmul {
public:
    __aicore__ inline void Init(GM_ADDR input, GM_ADDR x1, GM_ADDR x2, GM_ADDR y,
                               const AddcmulTilingData* data)
    {
        if (data == nullptr || data->blockFactor <= 0 || data->ubFactor <= 0) {
            count_ = 0;
            return;
        }
        const int64_t offset = GetBlockIdx() * data->blockFactor;
        count_ = offset < data->totalNum ? Min(data->blockFactor, data->totalNum - offset) : 0;
        tile_ = data->ubFactor;
        value_ = data->value;
        if (count_ == 0) { return; }
        input_.SetGlobalBuffer((__gm__ T*)input + offset, count_);
        x1_.SetGlobalBuffer((__gm__ T*)x1 + offset, count_);
        x2_.SetGlobalBuffer((__gm__ T*)x2 + offset, count_);
        y_.SetGlobalBuffer((__gm__ T*)y + offset, count_);
        pipe_.InitBuffer(q0_, BUFFER_NUM, tile_ * sizeof(T));
        pipe_.InitBuffer(q1_, BUFFER_NUM, tile_ * sizeof(T));
        pipe_.InitBuffer(q2_, BUFFER_NUM, tile_ * sizeof(T));
        pipe_.InitBuffer(qy_, BUFFER_NUM, tile_ * sizeof(T));
        pipe_.InitBuffer(tmp0_, tile_ * 2 * sizeof(float));
        pipe_.InitBuffer(tmp1_, tile_ * 2 * sizeof(float));
    }
    __aicore__ inline void Process()
    {
        if (tile_ <= 0) { return; }
        for (int64_t offset = 0; offset < count_; offset += tile_) {
            const uint32_t n = static_cast<uint32_t>(Min(tile_, count_ - offset));
            CopyIn(offset, n);
            Compute(n);
            auto out = qy_.DeQue<T>();
            DataCopyExtParams params{1, static_cast<uint32_t>(n * sizeof(T)), 0, 0, 0};
            DataCopyPad(y_[offset], out, params);
            qy_.FreeTensor(out);
        }
    }
private:
    __aicore__ inline int64_t Min(int64_t a, int64_t b) { return a < b ? a : b; }
    __aicore__ inline void CopyIn(int64_t offset, uint32_t n)
    {
        auto a = q0_.AllocTensor<T>();
        auto b = q1_.AllocTensor<T>();
        auto c = q2_.AllocTensor<T>();
        DataCopyExtParams params{1, static_cast<uint32_t>(n * sizeof(T)), 0, 0, 0};
        DataCopyPadExtParams<T> pad{false, 0, 0, 0};
        DataCopyPad(a, input_[offset], params, pad);
        DataCopyPad(b, x1_[offset], params, pad);
        DataCopyPad(c, x2_[offset], params, pad);
        q0_.EnQue(a); q1_.EnQue(b); q2_.EnQue(c);
    }
    __aicore__ inline void Compute(uint32_t n)
    {
        auto a = q0_.DeQue<T>();
        auto b = q1_.DeQue<T>();
        auto c = q2_.DeQue<T>();
        auto out = qy_.AllocTensor<T>();
        auto product = tmp0_.Get<float>();
        auto scale = tmp1_.Get<float>();
        Duplicate(scale, value_, n);
        if constexpr (sizeof(T) == sizeof(float)) {
            Mul(product, b, c, n);
            Mul(product, product, scale, n);
            Add(out, a, product, n);
        } else {
            // Promote operands and round only the final result to half.
            auto b32 = product[tile_];
            auto c32 = scale[tile_];
            Cast(b32, b, RoundMode::CAST_NONE, n);
            Cast(c32, c, RoundMode::CAST_NONE, n);
            Mul(product, b32, c32, n);
            Mul(product, product, scale, n);
            Cast(b32, a, RoundMode::CAST_NONE, n);
            Add(product, product, b32, n);
            Cast(out, product, RoundMode::CAST_RINT, n);
        }
        qy_.EnQue(out);
        q0_.FreeTensor(a); q1_.FreeTensor(b); q2_.FreeTensor(c);
    }
    TPipe pipe_;
    TQue<QuePosition::VECIN, BUFFER_NUM> q0_, q1_, q2_;
    TQue<QuePosition::VECOUT, BUFFER_NUM> qy_;
    TBuf<QuePosition::VECCALC> tmp0_, tmp1_;
    GlobalTensor<T> input_, x1_, x2_, y_;
    int64_t count_ = 0, tile_ = 0;
    float value_ = 1.0f;
};
}
#endif
