#ifndef CLIP_BY_VALUE_H
#define CLIP_BY_VALUE_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "clip_by_value_tiling_key.h"
#include "clip_by_value_tiling_data.h"

namespace NsClipByValue {
using namespace AscendC;

template <typename T>
class ClipByValue {
public:
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR lower, GM_ADDR upper, GM_ADDR y,
                                const ClipByValueTilingData* tiling)
    {
        blockLength_ = tiling->blockFactor;
        tileLength_ = static_cast<uint32_t>(tiling->ubFactor);
        const int64_t offset = static_cast<int64_t>(GetBlockIdx()) * blockLength_;
        xGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x) + offset, blockLength_);
        lowerGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(lower) + offset, blockLength_);
        upperGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(upper) + offset, blockLength_);
        yGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(y) + offset, blockLength_);
        const uint32_t bytes = tileLength_ * sizeof(T);
        pipe_.InitBuffer(xQueue_, BUFFER_COUNT, bytes);
        pipe_.InitBuffer(lowerQueue_, BUFFER_COUNT, bytes);
        pipe_.InitBuffer(upperQueue_, BUFFER_COUNT, bytes);
        pipe_.InitBuffer(yQueue_, BUFFER_COUNT, bytes);
    }

    __aicore__ inline void Process()
    {
        // The host assigns a whole number of aligned tiles to each core.
        for (int64_t offset = 0; offset < blockLength_; offset += tileLength_) {
            CopyIn(offset);
            Compute();
            CopyOut(offset);
        }
    }

private:
    __aicore__ inline void CopyIn(int64_t offset)
    {
        auto x = xQueue_.template AllocTensor<T>();
        auto lower = lowerQueue_.template AllocTensor<T>();
        auto upper = upperQueue_.template AllocTensor<T>();
        DataCopy(x, xGm_[offset], tileLength_);
        DataCopy(lower, lowerGm_[offset], tileLength_);
        DataCopy(upper, upperGm_[offset], tileLength_);
        xQueue_.EnQue(x);
        lowerQueue_.EnQue(lower);
        upperQueue_.EnQue(upper);
    }

    __aicore__ inline void Compute()
    {
        auto x = xQueue_.template DeQue<T>();
        auto lower = lowerQueue_.template DeQue<T>();
        auto upper = upperQueue_.template DeQue<T>();
        auto y = yQueue_.template AllocTensor<T>();
        Min(y, x, upper, tileLength_);
        PipeBarrier<PIPE_V>();
        Max(y, lower, y, tileLength_);
        yQueue_.EnQue(y);
        xQueue_.FreeTensor(x);
        lowerQueue_.FreeTensor(lower);
        upperQueue_.FreeTensor(upper);
    }

    __aicore__ inline void CopyOut(int64_t offset)
    {
        auto y = yQueue_.template DeQue<T>();
        DataCopy(yGm_[offset], y, tileLength_);
        yQueue_.FreeTensor(y);
    }

    static constexpr int32_t BUFFER_COUNT = 2;
    TPipe pipe_;
    TQue<QuePosition::VECIN, BUFFER_COUNT> xQueue_, lowerQueue_, upperQueue_;
    TQue<QuePosition::VECOUT, BUFFER_COUNT> yQueue_;
    GlobalTensor<T> xGm_, lowerGm_, upperGm_, yGm_;
    int64_t blockLength_ = 0;
    uint32_t tileLength_ = 0;
};

} // namespace NsClipByValue

#endif
