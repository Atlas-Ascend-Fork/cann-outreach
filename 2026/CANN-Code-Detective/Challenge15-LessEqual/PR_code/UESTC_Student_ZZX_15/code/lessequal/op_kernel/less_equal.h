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
        constexpr int64_t align = 128;
        tile_ = tiling->ubFactor;
        if (tiling->totalNum <= 0 || tiling->blockFactor <= 0 ||
            tile_ <= 0 || tile_ > 4096 || tile_ % align != 0) {
            return;
        }
        const int64_t start = static_cast<int64_t>(GetBlockIdx()) * tiling->blockFactor;
        if (start >= tiling->totalNum) {
            return;
        }
        const int64_t remaining = tiling->totalNum - start;
        length_ = remaining < tiling->blockFactor ? remaining : tiling->blockFactor;
        x1Gm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x1) + start, length_);
        x2Gm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x2) + start, length_);
        yGm_.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(y) + start, length_);
        pipe_.InitBuffer(x1Queue_, BUFFER_NUM, tile_ * sizeof(T));
        pipe_.InitBuffer(x2Queue_, BUFFER_NUM, tile_ * sizeof(T));
        pipe_.InitBuffer(yQueue_, BUFFER_NUM, tile_);
        pipe_.InitBuffer(mask_, ((tile_ / 8 + 31) / 32) * 32);
        pipe_.InitBuffer(ones_, tile_ * sizeof(T));
        pipe_.InitBuffer(zeros_, tile_ * sizeof(T));
        pipe_.InitBuffer(selected_, tile_ * sizeof(T));
        if constexpr (sizeof(T) == sizeof(float)) {
            pipe_.InitBuffer(halfResult_, tile_ * sizeof(half));
        }
    }

    __aicore__ inline void Process()
    {
        for (int64_t offset = 0; offset < length_; offset += tile_) {
            const int64_t remaining = length_ - offset;
            const int32_t count = remaining < tile_ ? remaining : tile_;
            CopyIn(offset, count);
            Compute(count);
            CopyOut(offset, count);
        }
    }

private:
    __aicore__ inline void CopyIn(int64_t offset, int32_t count)
    {
        constexpr int32_t dmaAlign = 32 / sizeof(T);
        const uint8_t rightPad = (dmaAlign - count % dmaAlign) % dmaAlign;
        auto a = x1Queue_.AllocTensor<T>();
        auto b = x2Queue_.AllocTensor<T>();
        const DataCopyParams params{1, static_cast<uint16_t>(count * sizeof(T)), 0, 0};
        const DataCopyPadParams padding{true, 0, rightPad, 0};
        DataCopyPad(a, x1Gm_[offset], params, padding);
        DataCopyPad(b, x2Gm_[offset], params, padding);
        x1Queue_.EnQue(a);
        x2Queue_.EnQue(b);
    }

    __aicore__ inline void Compute(int32_t count)
    {
        constexpr int32_t dmaAlign = 32 / sizeof(T);
        constexpr int32_t compareAlign = 128;
        const int32_t dmaCount = (count + dmaAlign - 1) / dmaAlign * dmaAlign;
        const int32_t compareCount = (count + compareAlign - 1) / compareAlign * compareAlign;
        auto a = x1Queue_.DeQue<T>();
        auto b = x2Queue_.DeQue<T>();
        auto y = yQueue_.AllocTensor<uint8_t>();
        auto mask = mask_.Get<uint8_t>();
        auto ones = ones_.Get<T>();
        auto zeros = zeros_.Get<T>();
        auto selected = selected_.Get<T>();
        // DMA pads to 32 bytes. Finish initializing the lanes Compare reads.
        if (dmaCount < compareCount) {
            Duplicate(a[dmaCount], static_cast<T>(0), compareCount - dmaCount);
            Duplicate(b[dmaCount], static_cast<T>(0), compareCount - dmaCount);
        }
        Duplicate(ones, static_cast<T>(1), compareCount);
        Duplicate(zeros, static_cast<T>(0), compareCount);
        PipeBarrier<PIPE_V>();
        Compare(mask, a, b, CMPMODE::LE, compareCount);
        PipeBarrier<PIPE_V>();
        Select(selected, mask, ones, zeros, SELMODE::VSEL_TENSOR_TENSOR_MODE, compareCount);
        PipeBarrier<PIPE_V>();
        if constexpr (sizeof(T) == sizeof(float)) {
            auto narrowed = halfResult_.Get<half>();
            Cast(narrowed, selected, RoundMode::CAST_NONE, compareCount);
            PipeBarrier<PIPE_V>();
            Cast(y, narrowed, RoundMode::CAST_NONE, compareCount);
        } else {
            Cast(y, selected, RoundMode::CAST_NONE, compareCount);
        }
        yQueue_.EnQue(y);
        x1Queue_.FreeTensor(a);
        x2Queue_.FreeTensor(b);
    }

    __aicore__ inline void CopyOut(int64_t offset, int32_t count)
    {
        auto y = yQueue_.DeQue<uint8_t>();
        const DataCopyParams params{1, static_cast<uint16_t>(count), 0, 0};
        DataCopyPad(yGm_[offset], y, params);
        yQueue_.FreeTensor(y);
    }

    TPipe pipe_;
    TQue<QuePosition::VECIN, BUFFER_NUM> x1Queue_, x2Queue_;
    TQue<QuePosition::VECOUT, BUFFER_NUM> yQueue_;
    TBuf<QuePosition::VECCALC> mask_, ones_, zeros_, selected_, halfResult_;
    GlobalTensor<T> x1Gm_, x2Gm_;
    GlobalTensor<uint8_t> yGm_;
    int64_t length_ = 0;
    int64_t tile_ = 0;
};

} // namespace NsLessEqual
#endif // LESSEQUAL_H
