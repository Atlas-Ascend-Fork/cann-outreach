#ifndef CLIPBYVALUE_H
#define CLIPBYVALUE_H
#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "clip_by_value_tiling_data.h"
#include "clip_by_value_tiling_key.h"
namespace NsClipByValue {
using namespace AscendC;
constexpr int32_t BUFFER_NUM = 1;
template <typename T> class ClipByValue {
public:
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR lower, GM_ADDR upper, GM_ADDR y, const ClipByValueTilingData* td) {
        total_ = td->totalNum; tile_ = td->ubFactor;
        x_.SetGlobalBuffer((__gm__ T*)x, total_); lo_.SetGlobalBuffer((__gm__ T*)lower, total_);
        hi_.SetGlobalBuffer((__gm__ T*)upper, total_); out_.SetGlobalBuffer((__gm__ T*)y, total_);
        pipe_.InitBuffer(qx_, BUFFER_NUM, tile_ * sizeof(T)); pipe_.InitBuffer(qlo_, BUFFER_NUM, tile_ * sizeof(T));
        pipe_.InitBuffer(qhi_, BUFFER_NUM, tile_ * sizeof(T)); pipe_.InitBuffer(qout_, BUFFER_NUM, tile_ * sizeof(T));
    }
    __aicore__ inline void Process() {
        for (int64_t off = 0; off < total_; off += tile_) {
            int64_t n = total_ - off < tile_ ? total_ - off : tile_;
            LocalTensor<T> x = qx_.AllocTensor<T>(); LocalTensor<T> lo = qlo_.AllocTensor<T>();
            LocalTensor<T> hi = qhi_.AllocTensor<T>();
            DataCopy(x, x_[off], n); DataCopy(lo, lo_[off], n); DataCopy(hi, hi_[off], n);
            qx_.EnQue(x); qlo_.EnQue(lo); qhi_.EnQue(hi);
            x = qx_.DeQue<T>(); lo = qlo_.DeQue<T>(); hi = qhi_.DeQue<T>();
            LocalTensor<T> result = qout_.AllocTensor<T>();
            Min(result, x, hi, n); Max(result, result, lo, n);
            qout_.EnQue(result); qx_.FreeTensor(x); qlo_.FreeTensor(lo); qhi_.FreeTensor(hi);
            result = qout_.DeQue<T>(); DataCopy(out_[off], result, n); qout_.FreeTensor(result);
        }
    }
private:
    TPipe pipe_; TQue<QuePosition::VECIN, BUFFER_NUM> qx_, qlo_, qhi_;
    TQue<QuePosition::VECOUT, BUFFER_NUM> qout_;
    GlobalTensor<T> x_, lo_, hi_, out_; int64_t total_ = 0, tile_ = 0;
};
}
#endif
