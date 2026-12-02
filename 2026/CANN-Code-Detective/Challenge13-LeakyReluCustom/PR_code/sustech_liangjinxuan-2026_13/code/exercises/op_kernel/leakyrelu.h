#ifndef LEAKYRELU_H
#define LEAKYRELU_H
#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "leakyrelu_tiling_data.h"
#include "leakyrelu_tiling_key.h"

namespace NsLeakyrelu {
using namespace AscendC;
constexpr int32_t BUFFER_NUM = 2;
template <typename T>
class Leakyrelu {
public:
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, const LeakyreluTilingData* data)
    {
        if (data->totalNum <= 0 || data->blockFactor <= 0 || data->ubFactor <= 0) return;
        const int64_t offset = static_cast<int64_t>(GetBlockIdx()) * data->blockFactor;
        if (offset >= data->totalNum) return;
        length_ = data->totalNum - offset;
        if (length_ > data->blockFactor) length_ = data->blockFactor;
        tile_ = data->ubFactor;
        slope_ = data->negativeSlope;
        x_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x) + offset, length_);
        y_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(y) + offset, length_);
        pipe_.InitBuffer(in_, BUFFER_NUM, tile_ * sizeof(T));
        pipe_.InitBuffer(out_, BUFFER_NUM, tile_ * sizeof(T));
        pipe_.InitBuffer(scratch_, 4 * tile_ * sizeof(float));
    }

    __aicore__ inline void Process()
    {
        if (tile_ <= 0) return;
        for (int64_t offset = 0; offset < length_; offset += tile_) {
            const int64_t remaining = length_ - offset;
            const uint32_t count = static_cast<uint32_t>(remaining < tile_ ? remaining : tile_);
            CopyIn(offset, count);
            Compute(count);
            CopyOut(offset, count);
        }
    }

private:
    __aicore__ inline void CopyIn(int64_t offset, uint32_t count)
    {
        auto input = in_.AllocTensor<T>();
        if (count * sizeof(T) % 32 == 0) {
            DataCopy(input, x_[offset], count);
        } else {
            const DataCopyExtParams params{1, static_cast<uint32_t>(count * sizeof(T)), 0, 0, 0};
            const DataCopyPadExtParams<T> padding{true, 0, 0, static_cast<T>(0)};
            DataCopyPad(input, x_[offset], params, padding);
        }
        in_.EnQue(input);
    }

    __aicore__ inline void Compute(uint32_t count)
    {
        auto input = in_.DeQue<T>();
        auto output = out_.AllocTensor<T>();
        auto work = scratch_.Get<float>();
        LocalTensor<float> values;
        if constexpr (sizeof(T) == sizeof(float)) {
            values = input;
        } else {
            values = work;
            Cast(values, input, RoundMode::CAST_NONE, count);
            PipeBarrier<PIPE_V>();
        }
        auto positive = work[tile_];
        auto negative = work[2 * tile_];
        auto constant = work[3 * tile_];
        Duplicate(constant, 0.0f, count);
        PipeBarrier<PIPE_V>();
        Max(positive, values, constant, count);
        Min(negative, values, constant, count);
        PipeBarrier<PIPE_V>();
        Duplicate(constant, slope_, count);
        PipeBarrier<PIPE_V>();
        Mul(negative, negative, constant, count);
        PipeBarrier<PIPE_V>();
        if constexpr (sizeof(T) == sizeof(float)) {
            Add(output, positive, negative, count);
        } else {
            Add(positive, positive, negative, count);
            PipeBarrier<PIPE_V>();
            Cast(output, positive, RoundMode::CAST_RINT, count);
        }
        out_.EnQue(output);
        in_.FreeTensor(input);
    }

    __aicore__ inline void CopyOut(int64_t offset, uint32_t count)
    {
        auto output = out_.DeQue<T>();
        if (count * sizeof(T) % 32 == 0) {
            DataCopy(y_[offset], output, count);
        } else {
            const DataCopyExtParams params{1, static_cast<uint32_t>(count * sizeof(T)), 0, 0, 0};
            DataCopyPad(y_[offset], output, params);
        }
        out_.FreeTensor(output);
    }

    TPipe pipe_;
    TQue<QuePosition::VECIN, BUFFER_NUM> in_;
    TQue<QuePosition::VECOUT, BUFFER_NUM> out_;
    TBuf<TPosition::VECCALC> scratch_;
    GlobalTensor<T> x_;
    GlobalTensor<T> y_;
    int64_t length_ = 0;
    int64_t tile_ = 0;
    float slope_ = 0.0f;
};
}
#endif
