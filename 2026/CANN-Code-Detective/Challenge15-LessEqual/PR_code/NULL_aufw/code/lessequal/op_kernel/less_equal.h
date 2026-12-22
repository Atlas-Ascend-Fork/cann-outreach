#ifndef LESS_EQUAL_H
#define LESS_EQUAL_H
#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "less_equal_tiling_data.h"
#include "less_equal_tiling_key.h"
namespace NsLessEqual {
using namespace AscendC;
template <typename T> class LessEqual {
public:
    __aicore__ inline void Init(GM_ADDR x1, GM_ADDR x2, GM_ADDR y, const LessEqualTilingData* info)
    {
        length_ = info->blockFactor; tile_ = info->ubFactor;
        const int64_t base = GetBlockIdx() * length_;
        left_.SetGlobalBuffer((__gm__ T*)x1 + base, length_);
        right_.SetGlobalBuffer((__gm__ T*)x2 + base, length_);
        output_.SetGlobalBuffer((__gm__ uint8_t*)y + base, length_);
        pipe_.InitBuffer(selectReserve_, 8192);
        pipe_.InitBuffer(leftQueue_, 1, tile_ * sizeof(T));
        pipe_.InitBuffer(rightQueue_, 1, tile_ * sizeof(T));
        pipe_.InitBuffer(outputQueue_, 1, tile_ * sizeof(uint8_t));
        pipe_.InitBuffer(mask_, tile_ / 8);
        pipe_.InitBuffer(ones_, tile_ * sizeof(T));
        pipe_.InitBuffer(selected_, tile_ * sizeof(T));
        if constexpr (sizeof(T) == 4) pipe_.InitBuffer(halfValues_, tile_ * sizeof(half));
    }
    __aicore__ inline void Process()
    {
        for (int64_t off = 0; off < length_; off += tile_) {
            const int64_t count = length_ - off < tile_ ? length_ - off : tile_;
            auto a = leftQueue_.AllocTensor<T>(); auto b = rightQueue_.AllocTensor<T>();
            DataCopy(a, left_[off], count); DataCopy(b, right_[off], count);
            leftQueue_.EnQue(a); rightQueue_.EnQue(b);
            a = leftQueue_.DeQue<T>(); b = rightQueue_.DeQue<T>();
            auto bits = mask_.Get<uint8_t>(); auto ones = ones_.Get<T>(); auto selected = selected_.Get<T>();
            Compare(bits, a, b, CMPMODE::LE, count);
            Duplicate(ones, static_cast<T>(1), count);
            Select(selected, bits, ones, static_cast<T>(0), SELMODE::VSEL_TENSOR_SCALAR_MODE, count);
            auto result = outputQueue_.AllocTensor<uint8_t>();
            if constexpr (sizeof(T) == 4) {
                auto tmp = halfValues_.Get<half>();
                Cast(tmp, selected, RoundMode::CAST_RINT, count);
                Cast(result, tmp, RoundMode::CAST_RINT, count);
            } else {
                Cast(result, selected, RoundMode::CAST_RINT, count);
            }
            outputQueue_.EnQue(result);
            leftQueue_.FreeTensor(a); rightQueue_.FreeTensor(b);
            result = outputQueue_.DeQue<uint8_t>();
            DataCopy(output_[off], result, count);
            outputQueue_.FreeTensor(result);
        }
    }
private:
    TPipe pipe_;
    TBuf<QuePosition::VECCALC> selectReserve_, mask_, ones_, selected_, halfValues_;
    TQue<QuePosition::VECIN, 1> leftQueue_, rightQueue_;
    TQue<QuePosition::VECOUT, 1> outputQueue_;
    GlobalTensor<T> left_, right_;
    GlobalTensor<uint8_t> output_;
    int64_t length_ = 0, tile_ = 0;
};
}
#endif
