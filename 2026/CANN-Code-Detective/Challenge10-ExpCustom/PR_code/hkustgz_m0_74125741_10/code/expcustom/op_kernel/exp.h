#ifndef EXP_H
#define EXP_H
#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "exp_tiling_data.h"
#include "exp_tiling_key.h"
namespace NsExp {
using namespace AscendC;
template <typename T>
class Exp {
public:
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, const ExpTilingData* tiling)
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
        if (length_ == tile_) {
            if (length_ == 4096) { Fast<4096>(); return; }
            if (length_ == 2048) { Fast<2048>(); return; }
            if (length_ == 8192) { Fast<8192>(); return; }
            if (length_ == 1024) { Fast<1024>(); return; }
        }
        LocalTensor<T> data(TPosition::VECCALC, 0, tile_);
        for (int64_t offset = 0; offset < length_; offset += tile_) {
            const uint32_t count = static_cast<uint32_t>(length_ - offset < tile_ ? length_ - offset : tile_);
            const bool aligned = (count * sizeof(T) % 32) == 0;
            if (aligned) {
                DataCopy(data, x_[offset], count);
            } else {
                DataCopyExtParams params{1, static_cast<uint32_t>(count * sizeof(T)), 0, 0, 0};
                DataCopyPadExtParams<T> padding{false, 0, 0, 0};
                DataCopyPad(data, x_[offset], params, padding);
            }
            SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
            AscendC::Exp(data, data, count);
            SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
            WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
            if (aligned) {
                DataCopy(y_[offset], data, count);
            } else {
                DataCopyExtParams params{1, static_cast<uint32_t>(count * sizeof(T)), 0, 0, 0};
                DataCopyPad(y_[offset], data, params);
            }
            // Reusing the in-place tile requires completed copy-out.
            if (offset + tile_ < length_) {
                SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
                WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
            }
        }
    }
private:
    template <uint32_t Count>
    __aicore__ inline void Fast()
    {
        LocalTensor<T> data(TPosition::VECCALC, 0, Count);
        DataCopy(data, x_, Count);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        constexpr uint32_t lanes = 256 / sizeof(T);
        AscendC::Exp(data, data, static_cast<uint64_t>(lanes), Count / lanes, {1, 1, 8, 8});
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        DataCopy(y_, data, Count);
    }
    GlobalTensor<T> x_, y_;
    int64_t length_ = 0;
    int64_t tile_ = 0;
};
} // namespace NsExp
#endif
