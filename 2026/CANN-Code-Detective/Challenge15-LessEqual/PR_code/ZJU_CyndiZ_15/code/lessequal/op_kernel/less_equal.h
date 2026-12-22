#ifndef LESSEQUAL_H
#define LESSEQUAL_H
#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "less_equal_tiling_data.h"
#include "less_equal_tiling_key.h"
namespace NsLessEqual {
using namespace AscendC;
constexpr int32_t BUFFER_NUM = 1;
template <typename T> class LessEqual {
public:
    __aicore__ inline void Init(GM_ADDR x1, GM_ADDR x2, GM_ADDR y, const LessEqualTilingData* td) {
        total_ = td->totalNum; tile_ = td->ubFactor;
        a_.SetGlobalBuffer((__gm__ T*)x1, total_); b_.SetGlobalBuffer((__gm__ T*)x2, total_);
        out_.SetGlobalBuffer((__gm__ uint8_t*)y, total_);
        pipe_.InitBuffer(qa_, BUFFER_NUM, tile_ * sizeof(T)); pipe_.InitBuffer(qb_, BUFFER_NUM, tile_ * sizeof(T));
        pipe_.InitBuffer(qout_, BUFFER_NUM, tile_); pipe_.InitBuffer(mask_, tile_ / 8);
        pipe_.InitBuffer(ones_, tile_ * sizeof(T)); pipe_.InitBuffer(selected_, tile_ * sizeof(T));
        pipe_.InitBuffer(half_, tile_ * sizeof(half));
    }
    __aicore__ inline void Process() {
        for (int64_t off = 0; off < total_; off += tile_) {
            int64_t n = total_ - off < tile_ ? total_ - off : tile_;
            LocalTensor<T> a = qa_.AllocTensor<T>(); LocalTensor<T> b = qb_.AllocTensor<T>();
            DataCopy(a, a_[off], n); DataCopy(b, b_[off], n);
            qa_.EnQue(a); qb_.EnQue(b); a = qa_.DeQue<T>(); b = qb_.DeQue<T>();
            LocalTensor<uint8_t> mask = mask_.Get<uint8_t>();
            LocalTensor<T> one = ones_.Get<T>(); LocalTensor<T> selected = selected_.Get<T>();
            LocalTensor<uint8_t> result = qout_.AllocTensor<uint8_t>();
            Compare(mask, a, b, CMPMODE::LE, n); Duplicate(one, static_cast<T>(1), n);
            Select(selected, mask, one, static_cast<T>(0), SELMODE::VSEL_TENSOR_SCALAR_MODE, n);
            if constexpr (sizeof(T) == 4) {
                LocalTensor<half> tmp = half_.Get<half>(); Cast(tmp, selected, RoundMode::CAST_RINT, n);
                Cast(result, tmp, RoundMode::CAST_RINT, n);
            } else { Cast(result, selected, RoundMode::CAST_RINT, n); }
            qout_.EnQue(result); qa_.FreeTensor(a); qb_.FreeTensor(b);
            result = qout_.DeQue<uint8_t>(); DataCopy(out_[off], result, n); qout_.FreeTensor(result);
        }
    }
private:
    TPipe pipe_; TQue<QuePosition::VECIN, BUFFER_NUM> qa_, qb_;
    TQue<QuePosition::VECOUT, BUFFER_NUM> qout_;
    TBuf<QuePosition::VECCALC> mask_, ones_, selected_, half_;
    GlobalTensor<T> a_, b_; GlobalTensor<uint8_t> out_;
    int64_t total_ = 0, tile_ = 0;
};
}
#endif
