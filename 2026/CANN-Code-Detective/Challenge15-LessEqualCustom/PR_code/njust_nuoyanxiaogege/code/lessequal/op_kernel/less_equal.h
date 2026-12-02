/*!
 * \file less_equal.h
 * \brief LessEqual 算子 kernel 类定义
 */

#ifndef LESSEQUAL_H
#define LESSEQUAL_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "less_equal_tiling_data.h"
#include "less_equal_tiling_key.h"

namespace NsLessEqual {

using namespace AscendC;

constexpr int32_t BUFFER_NUM = 2;

template <typename T>
class LessEqual {
public:
    __aicore__ inline void Init(GM_ADDR x1, GM_ADDR x2, GM_ADDR y, const LessEqualTilingData* tiling)
    {
        const int64_t offset = tiling->blockFactor * GetBlockIdx();
        tile_ = tiling->ubFactor;
        if (tile_ <= 0 || offset >= tiling->totalNum) {
            return;
        }
        const int64_t remaining = tiling->totalNum - offset;
        length_ = remaining < tiling->blockFactor ? remaining : tiling->blockFactor;
        inputX1_.SetGlobalBuffer((__gm__ T*)x1 + offset, length_);
        inputX2_.SetGlobalBuffer((__gm__ T*)x2 + offset, length_);
        output_.SetGlobalBuffer((__gm__ uint8_t*)y + offset, length_);
        pipe_.InitBuffer(queueX1_, BUFFER_NUM, tile_ * sizeof(T));
        pipe_.InitBuffer(queueX2_, BUFFER_NUM, tile_ * sizeof(T));
        pipe_.InitBuffer(queueY_, BUFFER_NUM, tile_ * sizeof(uint8_t));
        pipe_.InitBuffer(mask_, (tile_ / 8 + 31) / 32 * 32);
        pipe_.InitBuffer(ones_, tile_ * sizeof(T));
        pipe_.InitBuffer(zeros_, tile_ * sizeof(T));
        pipe_.InitBuffer(selected_, tile_ * sizeof(T));
        if constexpr (sizeof(T) == sizeof(float)) {
            pipe_.InitBuffer(selectedHalf_, tile_ * sizeof(half));
        }
        auto ones = ones_.Get<T>();
        auto zeros = zeros_.Get<T>();
        Duplicate(ones, static_cast<T>(1), tile_);
        Duplicate(zeros, static_cast<T>(0), tile_);
    }

    __aicore__ inline void Process()
    {
        for (int64_t offset = 0; offset < length_;) {
            const int64_t remaining = length_ - offset;
            const int64_t count = remaining < tile_ ? remaining : tile_;
            CopyIn(offset, count);
            Compute(count);
            CopyOut(offset, count);
            offset += count;
        }
    }

private:
    __aicore__ inline void CopyIn(int64_t offset, uint32_t count)
    {
        auto lhs = queueX1_.AllocTensor<T>();
        auto rhs = queueX2_.AllocTensor<T>();
        DataCopy(lhs, inputX1_[offset], count);
        DataCopy(rhs, inputX2_[offset], count);
        queueX1_.EnQue(lhs);
        queueX2_.EnQue(rhs);
    }

    __aicore__ inline void Compute(uint32_t count)
    {
        auto lhs = queueX1_.DeQue<T>();
        auto rhs = queueX2_.DeQue<T>();
        auto out = queueY_.AllocTensor<uint8_t>();
        auto mask = mask_.Get<uint8_t>();
        auto selected = selected_.Get<T>();
        Compare(mask, lhs, rhs, CMPMODE::LE, count);
        PipeBarrier<PIPE_V>();
        Select(selected, mask, ones_.Get<T>(), zeros_.Get<T>(), SELMODE::VSEL_TENSOR_TENSOR_MODE, count);
        PipeBarrier<PIPE_V>();
        if constexpr (sizeof(T) == sizeof(float)) {
            auto narrowed = selectedHalf_.Get<half>();
            Cast(narrowed, selected, RoundMode::CAST_RINT, count);
            PipeBarrier<PIPE_V>();
            Cast(out, narrowed, RoundMode::CAST_TRUNC, count);
        } else {
            Cast(out, selected, RoundMode::CAST_TRUNC, count);
        }
        queueY_.EnQue(out);
        queueX1_.FreeTensor(lhs);
        queueX2_.FreeTensor(rhs);
    }

    __aicore__ inline void CopyOut(int64_t offset, uint32_t count)
    {
        auto result = queueY_.DeQue<uint8_t>();
        DataCopy(output_[offset], result, count);
        queueY_.FreeTensor(result);
    }

    TPipe pipe_;
    TQue<QuePosition::VECIN, BUFFER_NUM> queueX1_, queueX2_;
    TQue<QuePosition::VECOUT, BUFFER_NUM> queueY_;
    TBuf<TPosition::VECCALC> mask_, ones_, zeros_, selected_, selectedHalf_;
    GlobalTensor<T> inputX1_, inputX2_;
    GlobalTensor<uint8_t> output_;
    int64_t length_ = 0;
    int64_t tile_ = 0;
};

} // namespace NsLessEqual
#endif // LESSEQUAL_H
