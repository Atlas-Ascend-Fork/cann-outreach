#ifndef ADDCMUL_H
#define ADDCMUL_H
#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "addcmul_tiling_data.h"
#include "addcmul_tiling_key.h"
namespace NsAddcmul {
using namespace AscendC;
constexpr int32_t BUFFER_NUM = 1;
template <typename T> class Addcmul {
public:
    __aicore__ inline void Init(GM_ADDR input, GM_ADDR x1, GM_ADDR x2, GM_ADDR y, const AddcmulTilingData* td) {
        total_ = td->totalNum; tile_ = td->ubFactor; value_ = td->value;
        a_.SetGlobalBuffer((__gm__ T*)input, total_); b_.SetGlobalBuffer((__gm__ T*)x1, total_);
        c_.SetGlobalBuffer((__gm__ T*)x2, total_); out_.SetGlobalBuffer((__gm__ T*)y, total_);
        pipe_.InitBuffer(qa_, BUFFER_NUM, tile_ * sizeof(T)); pipe_.InitBuffer(qb_, BUFFER_NUM, tile_ * sizeof(T));
        pipe_.InitBuffer(qc_, BUFFER_NUM, tile_ * sizeof(T)); pipe_.InitBuffer(qout_, BUFFER_NUM, tile_ * sizeof(T));
        if constexpr (sizeof(T) == 2) {
            pipe_.InitBuffer(tmpA_, tile_ * sizeof(float)); pipe_.InitBuffer(tmpB_, tile_ * sizeof(float));
            pipe_.InitBuffer(tmpC_, tile_ * sizeof(float));
        }
    }
    __aicore__ inline void Process() {
        for (int64_t offset = 0; offset < total_; offset += tile_) {
            int64_t n = total_ - offset < tile_ ? total_ - offset : tile_;
            LocalTensor<T> a = qa_.AllocTensor<T>(); LocalTensor<T> b = qb_.AllocTensor<T>();
            LocalTensor<T> c = qc_.AllocTensor<T>();
            DataCopy(a, a_[offset], n); DataCopy(b, b_[offset], n); DataCopy(c, c_[offset], n);
            qa_.EnQue(a); qb_.EnQue(b); qc_.EnQue(c);
            a = qa_.DeQue<T>(); b = qb_.DeQue<T>(); c = qc_.DeQue<T>();
            LocalTensor<T> result = qout_.AllocTensor<T>();
            if constexpr (sizeof(T) == 2) {
                LocalTensor<float> fa = tmpA_.Get<float>(); LocalTensor<float> fb = tmpB_.Get<float>();
                LocalTensor<float> fc = tmpC_.Get<float>();
                Cast(fa, a, RoundMode::CAST_NONE, n); Cast(fb, b, RoundMode::CAST_NONE, n);
                Cast(fc, c, RoundMode::CAST_NONE, n); Muls(fb, fb, value_, n);
                Mul(fb, fb, fc, n); Add(fa, fa, fb, n); Cast(result, fa, RoundMode::CAST_RINT, n);
            } else {
                Muls(b, b, value_, n); Mul(b, b, c, n); Add(result, a, b, n);
            }
            qout_.EnQue(result); qa_.FreeTensor(a); qb_.FreeTensor(b); qc_.FreeTensor(c);
            result = qout_.DeQue<T>(); DataCopy(out_[offset], result, n); qout_.FreeTensor(result);
        }
    }
private:
    TPipe pipe_;
    TQue<QuePosition::VECIN, BUFFER_NUM> qa_, qb_, qc_;
    TQue<QuePosition::VECOUT, BUFFER_NUM> qout_;
    TBuf<QuePosition::VECCALC> tmpA_, tmpB_, tmpC_;
    GlobalTensor<T> a_, b_, c_, out_;
    int64_t total_ = 0, tile_ = 0;
    float value_ = 1.0f;
};
}
#endif
