#ifndef LOGADDEXP_H
#define LOGADDEXP_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "logaddexp_tiling_data.h"
#include "logaddexp_tiling_key.h"

namespace NsLogaddexp {
using namespace AscendC;

constexpr int32_t kBuffers = 2;

template <typename T>
class Logaddexp {
public:
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, GM_ADDR z, const LogaddexpTilingData* tiling)
    {
        const int64_t offset = GetBlockIdx() * tiling->blockFactor;
        const int64_t remaining = tiling->totalNum - offset;
        length_ = remaining < tiling->blockFactor ? remaining : tiling->blockFactor;
        tile_ = tiling->ubFactor;
        x_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x) + offset, length_);
        y_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(y) + offset, length_);
        z_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(z) + offset, length_);
        pipe_.InitBuffer(inX_, kBuffers, tile_ * sizeof(T));
        pipe_.InitBuffer(inY_, kBuffers, tile_ * sizeof(T));
        pipe_.InitBuffer(out_, kBuffers, tile_ * sizeof(T));
    }

    __aicore__ inline void Process()
    {
        for (int64_t offset = 0; offset < length_; offset += tile_) {
            const int64_t remaining = length_ - offset;
            const uint32_t count = remaining < tile_ ? remaining : tile_;
            CopyIn(offset, count);
            Compute(count);
            CopyOut(offset, count);
        }
    }

private:
    __aicore__ inline void CopyIn(int64_t offset, uint32_t count)
    {
        auto x = inX_.AllocTensor<T>();
        auto y = inY_.AllocTensor<T>();
        if ((count * sizeof(T)) % 32 == 0) {
            DataCopy(x, x_[offset], count);
            DataCopy(y, y_[offset], count);
        } else {
            DataCopyExtParams params{1, static_cast<uint32_t>(count * sizeof(T)), 0, 0, 0};
            DataCopyPadExtParams<T> padding{false, 0, 0, 0};
            DataCopyPad(x, x_[offset], params, padding);
            DataCopyPad(y, y_[offset], params, padding);
        }
        inX_.EnQue(x);
        inY_.EnQue(y);
    }

    __aicore__ inline void Compute(uint32_t count)
    {
        auto x = inX_.DeQue<T>();
        auto y = inY_.DeQue<T>();
        auto z = out_.AllocTensor<T>();
        // max(x, y) + ln(1 + exp(-abs(x - y))) avoids exponentiating large inputs.
        Max(z, x, y, count);
        PipeBarrier<PIPE_V>();
        Sub(x, x, y, count);
        PipeBarrier<PIPE_V>();
        Abs(x, x, count);
        PipeBarrier<PIPE_V>();
        Muls(x, x, static_cast<T>(-1), count);
        PipeBarrier<PIPE_V>();
        Exp(x, x, count);
        PipeBarrier<PIPE_V>();
        Adds(x, x, static_cast<T>(1), count);
        PipeBarrier<PIPE_V>();
        Ln(x, x, count);
        PipeBarrier<PIPE_V>();
        Add(z, z, x, count);
        out_.EnQue(z);
        inX_.FreeTensor(x);
        inY_.FreeTensor(y);
    }

    __aicore__ inline void CopyOut(int64_t offset, uint32_t count)
    {
        auto z = out_.DeQue<T>();
        if ((count * sizeof(T)) % 32 == 0) {
            DataCopy(z_[offset], z, count);
        } else {
            DataCopyExtParams params{1, static_cast<uint32_t>(count * sizeof(T)), 0, 0, 0};
            DataCopyPad(z_[offset], z, params);
        }
        out_.FreeTensor(z);
    }

    TPipe pipe_;
    TQue<QuePosition::VECIN, kBuffers> inX_;
    TQue<QuePosition::VECIN, kBuffers> inY_;
    TQue<QuePosition::VECOUT, kBuffers> out_;
    GlobalTensor<T> x_, y_, z_;
    int64_t length_ = 0;
    int64_t tile_ = 0;
};
} // namespace NsLogaddexp
#endif
