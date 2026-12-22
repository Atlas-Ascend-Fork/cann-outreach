#ifndef SILU_H
#define SILU_H
#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "silu_tiling_data.h"
#include "silu_tiling_key.h"
namespace NsSilu {
using namespace AscendC;
constexpr int32_t BUFFER_NUM = 1;
template <typename T> class Silu {
public:
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, const SiluTilingData* td) {
        total_ = td->totalNum; tile_ = td->ubFactor;
        in_.SetGlobalBuffer((__gm__ T*)x, total_); out_.SetGlobalBuffer((__gm__ T*)y, total_);
        pipe_.InitBuffer(qin_, BUFFER_NUM, tile_ * sizeof(T)); pipe_.InitBuffer(qout_, BUFFER_NUM, tile_ * sizeof(T));
        pipe_.InitBuffer(xf_, tile_ * sizeof(float)); pipe_.InitBuffer(work_, tile_ * sizeof(float));
    }
    __aicore__ inline void Process() {
        for (int64_t off = 0; off < total_; off += tile_) {
            int64_t n = total_ - off < tile_ ? total_ - off : tile_;
            LocalTensor<T> x = qin_.AllocTensor<T>(); DataCopy(x, in_[off], n); qin_.EnQue(x); x = qin_.DeQue<T>();
            LocalTensor<T> result = qout_.AllocTensor<T>();
            LocalTensor<float> v = xf_.Get<float>(); LocalTensor<float> w = work_.Get<float>();
            if constexpr (sizeof(T) == 2) { Cast(v, x, RoundMode::CAST_NONE, n); }
            else { Adds(v, x, 0.0f, n); }
            Muls(w, v, -1.0f, n); Exp(w, w, n); Adds(w, w, 1.0f, n); Div(w, v, w, n);
            if constexpr (sizeof(T) == 2) { Cast(result, w, RoundMode::CAST_RINT, n); }
            else { Adds(result, w, 0.0f, n); }
            qout_.EnQue(result); qin_.FreeTensor(x); result = qout_.DeQue<T>();
            DataCopy(out_[off], result, n); qout_.FreeTensor(result);
        }
    }
private:
    TPipe pipe_; TQue<QuePosition::VECIN, BUFFER_NUM> qin_;
    TQue<QuePosition::VECOUT, BUFFER_NUM> qout_;
    TBuf<QuePosition::VECCALC> xf_, work_; GlobalTensor<T> in_, out_;
    int64_t total_ = 0, tile_ = 0;
};
}
#endif
