#ifndef SOFTMAX_H
#define SOFTMAX_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "softmax_tiling_data.h"
#include "softmax_tiling_key.h"

namespace NsSoftmax {
using namespace AscendC;
constexpr int64_t TILE_SIZE = 1024;

union FloatBits {
    float value;
    uint32_t bits;
};

template <typename T, bool Bfloat = false>
class Softmax {
public:
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, const SoftmaxTilingData* tiling)
    {
        axis_ = tiling->axisSize;
        inner_ = tiling->innerSize;
        slices_ = tiling->totalNum;
        first_ = GetBlockIdx() * tiling->blockFactor;
        last_ = first_ + tiling->blockFactor;
        last_ = last_ < slices_ ? last_ : slices_;
        input_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x));
        output_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(y));
        pipe_.InitBuffer(tile_, TILE_SIZE * sizeof(float));
    }

    __aicore__ inline void Process()
    {
        const auto values = tile_.Get<float>();
        for (int64_t slice = first_; slice < last_; ++slice) {
            const int64_t base = (slice / inner_) * axis_ * inner_ + slice % inner_;
            FloatBits negativeInf;
            negativeInf.bits = 0xff800000U;
            float maximum = negativeInf.value;
            bool invalid = false;
            for (int64_t i = 0; i < axis_; ++i) {
                FloatBits x;
                x.value = Load(base + i * inner_);
                const uint32_t magnitude = x.bits & 0x7fffffffU;
                invalid = invalid || magnitude > 0x7f800000U || x.bits == 0x7f800000U;
                maximum = x.value > maximum ? x.value : maximum;
            }
            FloatBits maxBits;
            maxBits.value = maximum;
            if (invalid || maxBits.bits == 0xff800000U) {
                FloatBits nan;
                nan.bits = 0x7fc00000U;
                for (int64_t i = 0; i < axis_; ++i) {
                    Store(base + i * inner_, nan.value);
                }
                continue;
            }

            float sum = 0.0f;
            float correction = 0.0f;
            for (int64_t start = 0; start < axis_; start += TILE_SIZE) {
                const int32_t count = TileCount(start);
                Exponentiate(values, base, start, count, maximum);
                for (int32_t j = 0; j < count; ++j) {
                    const float adjusted = values.GetValue(j) - correction;
                    const float updated = sum + adjusted;
                    correction = (updated - sum) - adjusted;
                    sum = updated;
                }
            }
            const float scale = 1.0f / sum;
            for (int64_t start = 0; start < axis_; start += TILE_SIZE) {
                const int32_t count = TileCount(start);
                if (axis_ > TILE_SIZE) {
                    Exponentiate(values, base, start, count, maximum);
                }
                for (int32_t j = 0; j < count; ++j) {
                    Store(base + (start + j) * inner_, values.GetValue(j) * scale);
                }
            }
        }
    }

private:
    __aicore__ inline float Load(int64_t index)
    {
        if constexpr (Bfloat) {
            FloatBits converted;
            converted.bits = static_cast<uint32_t>(input_.GetValue(index)) << 16;
            return converted.value;
        } else {
            return static_cast<float>(input_.GetValue(index));
        }
    }

    __aicore__ inline void Store(int64_t index, float value)
    {
        if constexpr (Bfloat) {
            FloatBits converted;
            converted.value = value;
            const uint32_t upper = converted.bits >> 16;
            const uint32_t rounded = converted.bits + 0x7fffU + (upper & 1U);
            output_.SetValue(index, static_cast<T>(rounded >> 16));
        } else {
            output_.SetValue(index, static_cast<T>(value));
        }
    }

    __aicore__ inline int32_t TileCount(int64_t start) const
    {
        const int64_t remaining = axis_ - start;
        return static_cast<int32_t>(remaining < TILE_SIZE ? remaining : TILE_SIZE);
    }

    __aicore__ inline void Exponentiate(const LocalTensor<float>& values, int64_t base,
                                      int64_t start, int32_t count, float maximum)
    {
        for (int32_t j = 0; j < count; ++j) {
            values.SetValue(j, Load(base + (start + j) * inner_) - maximum);
        }
        SetFlag<HardEvent::S_V>(EVENT_ID0);
        WaitFlag<HardEvent::S_V>(EVENT_ID0);
        Exp(values, values, count);
        SetFlag<HardEvent::V_S>(EVENT_ID0);
        WaitFlag<HardEvent::V_S>(EVENT_ID0);
    }

    TPipe pipe_;
    TBuf<QuePosition::VECCALC> tile_;
    GlobalTensor<T> input_;
    GlobalTensor<T> output_;
    int64_t axis_, inner_, slices_, first_, last_;
};
} // namespace NsSoftmax
#endif
