/*!
 * \file clip_by_value.h
 * \brief One UB buffer per operand with explicit vector and DMA dependencies.
 */
#ifndef CLIPBYVALUE_H
#define CLIPBYVALUE_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "clip_by_value_tiling_data.h"
#include "clip_by_value_tiling_key.h"

namespace NsClipByValue {

template <typename T, uint32_t FixedLength = 0>
__aicore__ inline void Clip(GM_ADDR x, GM_ADDR lower, GM_ADDR upper, GM_ADDR y,
                            const ClipByValueTilingData* tiling)
{
    using namespace AscendC;
    InitSocState();
    const uint32_t blockLength = FixedLength != 0 ? FixedLength : static_cast<uint32_t>(tiling->blockFactor);
    const uint32_t count = FixedLength != 0 ? FixedLength : static_cast<uint32_t>(tiling->ubFactor);
    const uint32_t start = GetBlockIdx() * blockLength;
    const uint32_t bytes = count * sizeof(T);

    GlobalTensor<T> xGm, lowerGm, upperGm, yGm;
    xGm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x) + start, blockLength);
    lowerGm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(lower) + start, blockLength);
    upperGm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(upper) + start, blockLength);
    yGm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(y) + start, blockLength);

    LocalTensor<T> xLocal(TPosition::VECIN, 0, count);
    LocalTensor<T> lowerLocal(TPosition::VECIN, bytes, count);
    LocalTensor<T> upperLocal(TPosition::VECIN, 2 * bytes, count);
    LocalTensor<T> yLocal(TPosition::VECOUT, 3 * bytes, count);

    for (uint32_t offset = 0; offset < blockLength; offset += count) {
        DataCopy(xLocal, xGm[offset], count);
        DataCopy(lowerLocal, lowerGm[offset], count);
        DataCopy(upperLocal, upperGm[offset], count);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        if constexpr (FixedLength != 0) {
            constexpr uint64_t lanes = 256 / sizeof(T);
            constexpr uint8_t repeats = FixedLength / lanes;
            Min(yLocal, xLocal, upperLocal, lanes, repeats, {1, 1, 1, 8, 8, 8});
            PipeBarrier<PIPE_V>();
            Max(yLocal, yLocal, lowerLocal, lanes, repeats, {1, 1, 1, 8, 8, 8});
        } else {
            Min(yLocal, xLocal, upperLocal, count);
            PipeBarrier<PIPE_V>();
            Max(yLocal, yLocal, lowerLocal, count);
        }
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        DataCopy(yGm[offset], yLocal, count);
        if (offset + count < blockLength) {
            SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
            WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
        }
    }
}

} // namespace NsClipByValue

#endif
