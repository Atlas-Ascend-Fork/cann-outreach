#ifndef SQRT_H
#define SQRT_H
#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "sqrt_tiling_data.h"
#include "sqrt_tiling_key.h"
namespace NsSqrt {
using namespace AscendC;
template <typename T>
class Sqrt {
public:
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, const SqrtTilingData* tiling)
    {
        const int64_t start = GetBlockIdx() * tiling->blockFactor;
        const int64_t remaining = tiling->totalNum - start;
        length_ = remaining > 0 ? (remaining < tiling->blockFactor ? remaining : tiling->blockFactor) : 0;
        tile_ = tiling->ubFactor;
        x_.SetGlobalBuffer((__gm__ T*)x + start);
        y_.SetGlobalBuffer((__gm__ T*)y + start);
    }
    __aicore__ inline void Process()
    {
        if (length_ == 0) return;

        LocalTensor<T> data(TPosition::VECCALC, 0, 2 * tile_);
        LocalTensor<T> result(TPosition::VECCALC, 2 * tile_ * sizeof(T) + 32, 2 * tile_);
        const uint32_t prefix = length_ >= 2 * tile_ && tile_ * sizeof(T) >= 64 ? tile_ / 2 / (32 / sizeof(T)) * (32 / sizeof(T)) : tile_;
        const uint32_t tiles = length_ <= prefix ? 1 : (length_ - prefix - 1) / tile_ + 2;
        for (uint32_t step = 0; step <= tiles; ++step) {
            if (step < tiles) {
                const uint32_t slot = step % 2;
                if (step >= 2) WaitFlag<HardEvent::V_MTE2>(slot);
                const int64_t offset = step ? prefix + (step - 1) * tile_ : 0;
                const uint32_t count = step ? Count(offset) : LengthUpTo(prefix);
                auto input = data[slot * tile_];
                if (count * sizeof(T) % 32 == 0) {
                    DataCopy(input, x_[offset], count);
                } else {
                    DataCopyExtParams copy{1, static_cast<uint32_t>(count * sizeof(T)), 0, 0, 0};
                    DataCopyPad(input, x_[offset], copy, DataCopyPadExtParams<T>{});
                }
                SetFlag<HardEvent::MTE2_V>(slot);
            }

            if (step == 0) continue;
            const uint32_t i = step - 1, slot = i % 2;
            const int64_t offset = i ? prefix + (i - 1) * tile_ : 0;
            const uint32_t count = i ? Count(offset) : LengthUpTo(prefix);
            auto output = result[slot * tile_];
            WaitFlag<HardEvent::MTE2_V>(slot);
            if (i >= 2) WaitFlag<HardEvent::MTE3_V>(slot);
            AscendC::Sqrt(output, data[slot * tile_], count);
            if (i + 2 < tiles) SetFlag<HardEvent::V_MTE2>(slot);
            SetFlag<HardEvent::V_MTE3>(slot);
            WaitFlag<HardEvent::V_MTE3>(slot);
            if (count * sizeof(T) % 32 == 0) {
                DataCopy(y_[offset], output, count);
            } else {
                DataCopyExtParams copy{1, static_cast<uint32_t>(count * sizeof(T)), 0, 0, 0};
                DataCopyPad(y_[offset], output, copy);
            }
            if (i + 2 < tiles) SetFlag<HardEvent::MTE3_V>(slot);
        }
    }
private:
    __aicore__ inline uint32_t LengthUpTo(uint32_t limit) const
    {
        return length_ < limit ? static_cast<uint32_t>(length_) : limit;
    }

    __aicore__ inline uint32_t Count(int64_t offset) const
    {
        const int64_t remaining = length_ - offset;
        return static_cast<uint32_t>(remaining < tile_ ? remaining : tile_);
    }
    GlobalTensor<T> x_, y_;
    int64_t length_ = 0;
    int64_t tile_ = 0;
};
} // namespace NsSqrt
#endif
