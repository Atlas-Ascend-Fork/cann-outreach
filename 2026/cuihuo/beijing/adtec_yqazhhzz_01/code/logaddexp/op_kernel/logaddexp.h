#ifndef LOGADDEXP_H
#define LOGADDEXP_H
#include "kernel_operator.h"
#include "logaddexp_tiling_data.h"
#include "logaddexp_tiling_key.h"
namespace NsLogaddexp {
using namespace AscendC;
template<class T> class Logaddexp {
    GlobalTensor<T> xGm, yGm, zGm;
    int64_t length, tile, stride;
    __aicore__ inline static void Compute(
        LocalTensor<T> x, LocalTensor<T> y, LocalTensor<T> z, uint32_t count)
    {
        SetMaskCount();
        SetVectorMask<T, MaskMode::COUNTER>(count);
        ComputeMasked(x, y, z);
        SetMaskNorm();
        ResetMask();
    }
    __aicore__ inline static void ComputeMasked(LocalTensor<T> x, LocalTensor<T> y, LocalTensor<T> z) {
        const BinaryRepeatParams b{1,1,1,8,8,8};
        const UnaryRepeatParams u{1,1,8,8};
        Max<T,false>(z,x,y,MASK_PLACEHOLDER,1,b);
        Min<T,false>(x,x,y,MASK_PLACEHOLDER,1,b);
        Sub<T,false>(x,x,z,MASK_PLACEHOLDER,1,b);
        Exp<T,false>(x,x,MASK_PLACEHOLDER,1,u);
        Adds<T,false>(x,x,static_cast<T>(1.0f),MASK_PLACEHOLDER,1,u);
        Ln<T,false>(x,x,MASK_PLACEHOLDER,1,u);
        Add<T,false>(z,z,x,MASK_PLACEHOLDER,1,b);
    }
    __aicore__ inline LocalTensor<T> Buf(unsigned slot, unsigned field) {
        return LocalTensor<T>(TPosition::VECCALC, static_cast<uint32_t>((3 * slot + field) * (tile * sizeof(T) + 256)), tile);
    }
    __aicore__ inline void Load(unsigned slot, int64_t offset, uint32_t n) {
        auto x = Buf(slot, 0); auto y = Buf(slot, 1);
        if (n % (32 / sizeof(T)) == 0) {
            DataCopy(x, xGm[offset], n); DataCopy(y, yGm[offset], n);
        } else {
            DataCopyExtParams p{1, static_cast<uint32_t>(n * sizeof(T)), 0, 0, 0};
            DataCopyPadExtParams<T> pad{false, 0, 0, 0};
            DataCopyPad(x, xGm[offset], p, pad); DataCopyPad(y, yGm[offset], p, pad);
        }
        SetFlag<HardEvent::MTE2_V>(slot);
    }
    __aicore__ inline void Store(unsigned slot, int64_t offset, uint32_t count)
    {
        auto z = Buf(slot, 2);
        SetFlag<HardEvent::V_MTE3>(slot);
        WaitFlag<HardEvent::V_MTE3>(slot);
        if (count % (32 / sizeof(T)) == 0) {
            DataCopy(zGm[offset], z, count);
        } else {
            DataCopyExtParams params{1, static_cast<uint32_t>(count * sizeof(T)), 0, 0, 0};
            DataCopyPad(zGm[offset], z, params);
        }
    }

public:
    // The tiling key guarantees one tile per core. Static UB offsets let the
    // compiler emit the DMA descriptors without computing buffer addresses.
    template <bool Aligned>
    __aicore__ inline static void RunSingleTile(
        GM_ADDR xPtr, GM_ADDR yPtr, GM_ADDR zPtr, const LogaddexpTilingData* cfg)
    {
        constexpr uint32_t slotElements = 4096;
        constexpr uint32_t bankOffset = 256;
        constexpr uint32_t tileBytes = slotElements * sizeof(T);
        const uint32_t block = cfg->blockFactor;
        const uint32_t start = static_cast<uint32_t>(GetBlockIdx()) * block;
        const uint32_t left = static_cast<uint32_t>(cfg->totalNum) - start;
        const uint32_t count = left < block ? left : block;
        GlobalTensor<T> inputX, inputY, output;
        inputX.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(xPtr) + start);
        inputY.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(yPtr) + start);
        output.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(zPtr) + start);
        LocalTensor<T> x(TPosition::VECCALC, 0, slotElements);
        LocalTensor<T> y(TPosition::VECCALC, tileBytes + bankOffset, slotElements);
        LocalTensor<T> z(TPosition::VECCALC, 2 * (tileBytes + bankOffset), slotElements);
        constexpr uint32_t dmaBlockBytes = 32;
        const DataCopyParams alignedParams{1, static_cast<uint16_t>(count * sizeof(T) / dmaBlockBytes), 0, 0};
        const DataCopyExtParams tailParams{1, static_cast<uint32_t>(count * sizeof(T)), 0, 0, 0};
        if constexpr (Aligned) {
            DataCopy(x, inputX, alignedParams);
            DataCopy(y, inputY, alignedParams);
        } else {
            DataCopyPadExtParams<T> pad{false, 0, 0, 0};
            DataCopyPad(x, inputX, tailParams, pad);
            DataCopyPad(y, inputY, tailParams, pad);
        }
        SetFlag<HardEvent::MTE2_V>(0);
        WaitFlag<HardEvent::MTE2_V>(0);
        Compute(x, y, z, count);
        SetFlag<HardEvent::V_MTE3>(0);
        WaitFlag<HardEvent::V_MTE3>(0);
        if constexpr (Aligned) {
            DataCopy(output, z, alignedParams);
        } else {
            DataCopyPad(output, z, tailParams);
        }
    }

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, GM_ADDR z, const LogaddexpTilingData* cfg)
    {
        tile = cfg->ubFactor;
        const bool striped = cfg->blockFactor > tile;
        const int64_t start = GetBlockIdx() * (striped ? tile : cfg->blockFactor);
        const int64_t available = cfg->totalNum - start;
        length = 0;
        if (available <= 0) {
            return;
        }
        if (striped) {
            stride = GetBlockNum() * tile;
            const int64_t tail = cfg->tailElements - start;
            const int64_t localTail = tail <= 0 ? 0 : (tail < tile ? tail : tile);
            length = cfg->fullRounds * tile + localTail;
        } else {
            length = available < cfg->blockFactor ? available : cfg->blockFactor;
        }
        xGm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x) + start);
        yGm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(y) + start);
        zGm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(z) + start);
    }

    __aicore__ inline void Process()
    {
        if (length == 0) {
            return;
        }
        if (length <= tile) {
            Load(0, 0, length);
            WaitFlag<HardEvent::MTE2_V>(0);
            Compute(Buf(0, 0), Buf(0, 1), Buf(0, 2), length);
            Store(0, 0, length);
            return;
        }

        Load(0, 0, tile);
        SetMaskCount();
        SetVectorMask<T, MaskMode::COUNTER>(tile);
        unsigned slot = 0;
        int64_t offset = 0;
        for (int64_t remaining = length; remaining > 0; remaining -= tile, offset += stride, slot ^= 1) {
            const uint32_t count = remaining < tile ? remaining : tile;
            if (remaining > tile) {
                if (offset != 0) {
                    WaitFlag<HardEvent::V_MTE2>(slot ^ 1);
                }
                const int64_t next = remaining - tile;
                Load(slot ^ 1, offset + stride, next < tile ? next : tile);
            }
            if (offset >= 2 * stride) {
                WaitFlag<HardEvent::MTE3_V>(slot);
            }
            WaitFlag<HardEvent::MTE2_V>(slot);
            if (count != tile) {
                SetVectorMask<T, MaskMode::COUNTER>(count);
            }
            ComputeMasked(Buf(slot, 0), Buf(slot, 1), Buf(slot, 2));
            if (remaining > 2 * tile) {
                SetFlag<HardEvent::V_MTE2>(slot);
            }
            Store(slot, offset, count);
            if (remaining > 2 * tile) {
                SetFlag<HardEvent::MTE3_V>(slot);
            }
        }
        SetMaskNorm();
        ResetMask();
    }
};
}
#endif
