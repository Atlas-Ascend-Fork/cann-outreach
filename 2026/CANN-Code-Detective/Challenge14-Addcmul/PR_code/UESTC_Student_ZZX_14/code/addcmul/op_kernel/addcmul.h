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
    __aicore__ inline void Init(GM_ADDR input, GM_ADDR x1, GM_ADDR x2, GM_ADDR y, const AddcmulTilingData* data)
    {
        length_ = 0;
        tile_ = data->ubFactor;
        if (data->totalNum <= 0 || data->blockFactor <= 0 || tile_ <= 0) {
            return;
        }
        const int64_t offset = static_cast<int64_t>(GetBlockIdx()) * data->blockFactor;
        const int64_t remaining = data->totalNum - offset;
        if (remaining <= 0) {
            return;
        }
        length_ = remaining < data->blockFactor ? remaining : data->blockFactor;
        value_ = data->value;
        aGM_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(input) + offset, length_);
        bGM_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x1) + offset, length_);
        cGM_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x2) + offset, length_);
        yGM_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(y) + offset, length_);
        pipe_.InitBuffer(aQ_, BUFFER_NUM, tile_ * sizeof(T));
        pipe_.InitBuffer(bQ_, BUFFER_NUM, tile_ * sizeof(T));
        pipe_.InitBuffer(cQ_, BUFFER_NUM, tile_ * sizeof(T));
        pipe_.InitBuffer(yQ_, BUFFER_NUM, tile_ * sizeof(T));
        pipe_.InitBuffer(fa_, tile_ * sizeof(float));
        pipe_.InitBuffer(fb_, tile_ * sizeof(float));
        pipe_.InitBuffer(fc_, tile_ * sizeof(float));
        pipe_.InitBuffer(tmp_, tile_ * sizeof(float));
    }
    __aicore__ inline void Process()
    {
        if (length_ <= 0 || tile_ <= 0) {
            return;
        }
        for (int64_t offset = 0; offset < length_; offset += tile_) {
            const int64_t n = length_ - offset < tile_ ? length_ - offset : tile_;
            CopyIn(offset, n);
            Compute(n);
            CopyOut(offset, n);
        }
    }
private:
    __aicore__ inline void CopyIn(int64_t offset, int64_t n)
    {
        auto a = aQ_.AllocTensor<T>();
        auto b = bQ_.AllocTensor<T>();
        auto c = cQ_.AllocTensor<T>();
        DataCopyParams params{1, static_cast<uint16_t>(n * sizeof(T)), 0, 0};
        DataCopyPad(a, aGM_[offset], params, {false, 0, 0, 0});
        DataCopyPad(b, bGM_[offset], params, {false, 0, 0, 0});
        DataCopyPad(c, cGM_[offset], params, {false, 0, 0, 0});
        aQ_.EnQue(a); bQ_.EnQue(b); cQ_.EnQue(c);
    }
    __aicore__ inline void Compute(int64_t n)
    {
        auto a = aQ_.DeQue<T>();
        auto b = bQ_.DeQue<T>();
        auto c = cQ_.DeQue<T>();
        auto y = yQ_.AllocTensor<T>();
        auto tmp = tmp_.Get<float>();
        Duplicate(tmp, value_, n);
        if constexpr (sizeof(T) == 2) {
            auto af = fa_.Get<float>();
            auto bf = fb_.Get<float>();
            auto cf = fc_.Get<float>();
            Cast(af, a, RoundMode::CAST_NONE, n);
            Cast(bf, b, RoundMode::CAST_NONE, n);
            Cast(cf, c, RoundMode::CAST_NONE, n);
            Mul(tmp, tmp, bf, n);
            Mul(tmp, tmp, cf, n);
            Add(tmp, tmp, af, n);
            Cast(y, tmp, RoundMode::CAST_RINT, n);
        } else {
            Mul(tmp, tmp, b, n);
            Mul(tmp, tmp, c, n);
            Add(y, tmp, a, n);
        }
        yQ_.EnQue(y);
        aQ_.FreeTensor(a); bQ_.FreeTensor(b); cQ_.FreeTensor(c);
    }
    __aicore__ inline void CopyOut(int64_t offset, int64_t n)
    {
        auto y = yQ_.DeQue<T>();
        DataCopyParams params{1, static_cast<uint16_t>(n * sizeof(T)), 0, 0};
        DataCopyPad(yGM_[offset], y, params);
        yQ_.FreeTensor(y);
    }
    TPipe pipe_;
    TQue<QuePosition::VECIN, BUFFER_NUM> aQ_, bQ_, cQ_;
    TQue<QuePosition::VECOUT, BUFFER_NUM> yQ_;
    TBuf<QuePosition::VECCALC> fa_, fb_, fc_, tmp_;
    GlobalTensor<T> aGM_, bGM_, cGM_, yGM_;
    int64_t length_ = 0, tile_ = 0;
    float value_ = 1.0f;
};
}
#endif
