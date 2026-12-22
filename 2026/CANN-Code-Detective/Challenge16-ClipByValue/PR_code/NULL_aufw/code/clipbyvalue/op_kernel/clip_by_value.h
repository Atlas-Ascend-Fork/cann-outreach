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
        length_ = info->blockFactor;
        tile_ = info->ubFactor;
        const int64_t start = GetBlockIdx() * length_;
        x_.SetGlobalBuffer((__gm__ T*)x + start, length_);
        low_.SetGlobalBuffer((__gm__ T*)lower + start, length_);
        high_.SetGlobalBuffer((__gm__ T*)upper + start, length_);
        y_.SetGlobalBuffer((__gm__ T*)y + start, length_);
        pipe_.InitBuffer(qx_, 1, tile_ * sizeof(T));
        pipe_.InitBuffer(ql_, 1, tile_ * sizeof(T));
        pipe_.InitBuffer(qh_, 1, tile_ * sizeof(T));
        pipe_.InitBuffer(qy_, 1, tile_ * sizeof(T));
    }
    __aicore__ inline void Process()
    {
        for (int64_t offset = 0; offset < length_; offset += tile_) {
            const int64_t count = length_ - offset < tile_ ? length_ - offset : tile_;
            auto x = qx_.AllocTensor<T>();
            auto lo = ql_.AllocTensor<T>();
            auto hi = qh_.AllocTensor<T>();
            DataCopy(x, x_[offset], count);
            DataCopy(lo, low_[offset], count);
            DataCopy(hi, high_[offset], count);
            qx_.EnQue(x); ql_.EnQue(lo); qh_.EnQue(hi);
            x = qx_.DeQue<T>(); lo = ql_.DeQue<T>(); hi = qh_.DeQue<T>();
            auto out = qy_.AllocTensor<T>();
            Min(out, x, hi, count);
            Max(out, out, lo, count);
            qy_.EnQue(out);
            qx_.FreeTensor(x); ql_.FreeTensor(lo); qh_.FreeTensor(hi);
            out = qy_.DeQue<T>();
            DataCopy(y_[offset], out, count);
            qy_.FreeTensor(out);
        }
    }
private:
    TPipe pipe_;
    TQue<QuePosition::VECIN, 1> qx_, ql_, qh_;
    TQue<QuePosition::VECOUT, 1> qy_;
    GlobalTensor<T> x_, low_, high_, y_;
    int64_t length_ = 0, tile_ = 0;
};
}
#endif
