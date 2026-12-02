#ifndef CLIP_BY_VALUE_H
#define CLIP_BY_VALUE_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "clip_by_value_tiling_data.h"
#include "clip_by_value_tiling_key.h"

namespace NsClipByValue {

using namespace AscendC;
using namespace ClipByValueConfig;

template <typename T>
class ClipByValue {
public:
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR lower, GM_ADDR upper, GM_ADDR y,
                                const ClipByValueTilingData* data)
    {
        count_ = 0;
        constexpr int64_t alignment = kCopyAlignment / sizeof(T);
        tile_ = data->ubFactor;
        if (data->totalNum <= 0 || data->blockFactor <= 0 || data->blockFactor % alignment != 0 ||
            tile_ <= 0 || tile_ > kMaxTileElements || tile_ % alignment != 0) {
            return;
        }
        const int64_t start = static_cast<int64_t>(GetBlockIdx()) * data->blockFactor;
        if (start >= data->totalNum) {
            return;
        }
        const int64_t remaining = data->totalNum - start;
        count_ = remaining < data->blockFactor ? remaining : data->blockFactor;
        xGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x) + start, count_);
        lowerGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(lower) + start, count_);
        upperGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(upper) + start, count_);
        yGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(y) + start, count_);
        const uint32_t tileBytes = static_cast<uint32_t>(tile_ * sizeof(T));
        pipe_.InitBuffer(xQueue_, kQueueDepth, tileBytes);
        pipe_.InitBuffer(lowerQueue_, kQueueDepth, tileBytes);
        pipe_.InitBuffer(upperQueue_, kQueueDepth, tileBytes);
        pipe_.InitBuffer(yQueue_, kQueueDepth, tileBytes);
    }

    __aicore__ inline void Process()
    {
        for (int64_t offset = 0; offset < count_; offset += tile_) {
            const int64_t remaining = count_ - offset;
            const auto size = static_cast<uint32_t>(remaining < tile_ ? remaining : tile_);
            CopyIn(offset, size);
            Compute(size);
            CopyOut(offset, size);
        }
    }

private:
    __aicore__ inline void CopyIn(int64_t offset, uint32_t size)
    {
        auto x = xQueue_.AllocTensor<T>();
        auto lower = lowerQueue_.AllocTensor<T>();
        auto upper = upperQueue_.AllocTensor<T>();
        const uint32_t bytes = size * sizeof(T);
        if (bytes % kCopyAlignment == 0) {
            DataCopy(x, xGm_[offset], size);
            DataCopy(lower, lowerGm_[offset], size);
            DataCopy(upper, upperGm_[offset], size);
        } else {
            const DataCopyParams transfer{1, static_cast<uint16_t>(bytes), 0, 0};
            DataCopyPad(x, xGm_[offset], transfer, {false, 0, 0, 0});
            DataCopyPad(lower, lowerGm_[offset], transfer, {false, 0, 0, 0});
            DataCopyPad(upper, upperGm_[offset], transfer, {false, 0, 0, 0});
        }
        xQueue_.EnQue(x);
        lowerQueue_.EnQue(lower);
        upperQueue_.EnQue(upper);
    }

    __aicore__ inline void Compute(uint32_t size)
    {
        auto x = xQueue_.DeQue<T>();
        auto lower = lowerQueue_.DeQue<T>();
        auto upper = upperQueue_.DeQue<T>();
        auto y = yQueue_.AllocTensor<T>();
        Min(y, x, upper, size);
        PipeBarrier<PIPE_V>();
        Max(y, y, lower, size);
        yQueue_.EnQue(y);
        xQueue_.FreeTensor(x);
        lowerQueue_.FreeTensor(lower);
        upperQueue_.FreeTensor(upper);
    }

    __aicore__ inline void CopyOut(int64_t offset, uint32_t size)
    {
        auto y = yQueue_.DeQue<T>();
        const uint32_t bytes = size * sizeof(T);
        if (bytes % kCopyAlignment == 0) {
            DataCopy(yGm_[offset], y, size);
        } else {
            const DataCopyParams transfer{1, static_cast<uint16_t>(bytes), 0, 0};
            DataCopyPad(yGm_[offset], y, transfer);
        }
        yQueue_.FreeTensor(y);
    }

    TPipe pipe_;
    TQue<QuePosition::VECIN, kQueueDepth> xQueue_, lowerQueue_, upperQueue_;
    TQue<QuePosition::VECOUT, kQueueDepth> yQueue_;
    GlobalTensor<T> xGm_, lowerGm_, upperGm_, yGm_;
    int64_t count_ = 0;
    int64_t tile_ = 0;
};

} // namespace NsClipByValue

#endif
