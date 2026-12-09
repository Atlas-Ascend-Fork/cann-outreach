#ifndef ADDCMUL_H
#define ADDCMUL_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "addcmul_tiling_data.h"
#include "addcmul_tiling_key.h"

namespace NsAddcmul {

template <typename T>
__aicore__ inline void Load(const AscendC::LocalTensor<T>& dst, const AscendC::GlobalTensor<T>& src,
                            uint32_t length, bool aligned, const AscendC::DataCopyExtParams& copy)
{
    if (aligned) {
        AscendC::DataCopy(dst, src, length);
    } else {
        const AscendC::DataCopyPadExtParams<T> padding{false, 0, 0, 0};
        AscendC::DataCopyPad(dst, src, copy, padding);
    }
}

template <typename T, uint32_t FixedLength = 0, bool UnitValue = false, bool HalfValue = false>
__aicore__ inline void Run(GM_ADDR input, GM_ADDR x1, GM_ADDR x2, GM_ADDR y,
                           const AddcmulTilingData* tiling)
{
    using namespace AscendC;
    InitSocState();
    const uint32_t blockLength = FixedLength ? FixedLength : static_cast<uint32_t>(tiling->blockFactor);
    const uint32_t count = FixedLength ? FixedLength : static_cast<uint32_t>(tiling->ubFactor);
    const float value = UnitValue ? 1.0F : HalfValue ? 0.5F : tiling->value;
    const uint32_t start = GetBlockIdx() * blockLength;
    const uint32_t bytes = count * sizeof(T);
    const uint32_t remaining = FixedLength ? FixedLength : static_cast<uint32_t>(tiling->totalNum) - start;
    const uint32_t workLength = remaining < blockLength ? remaining : blockLength;
    GlobalTensor<T> baseGm, x1Gm, x2Gm, yGm;
    baseGm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(input) + start, workLength);
    x1Gm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x1) + start, workLength);
    x2Gm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x2) + start, workLength);
    yGm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(y) + start, workLength);
    LocalTensor<T> baseUb(TPosition::VECCALC, 0, count);
    LocalTensor<T> x1Ub(TPosition::VECIN, bytes, count);
    LocalTensor<T> x2Ub(TPosition::VECIN, 2 * bytes, count);

    for (uint32_t offset = 0; offset < workLength; offset += count) {
        const uint32_t length = workLength - offset < count ? workLength - offset : count;
        const bool aligned = (length * sizeof(T)) % 32 == 0;
        const DataCopyExtParams copy{1, static_cast<uint32_t>(length * sizeof(T)), 0, 0, 0};
        if constexpr (FixedLength != 0) {
            if constexpr (sizeof(T) == sizeof(half)) {
                Load(baseUb, baseGm[offset], length, aligned, copy);
                SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
                Load(x1Ub, x1Gm[offset], length, aligned, copy);
                Load(x2Ub, x2Gm[offset], length, aligned, copy);
                SetFlag<HardEvent::MTE2_V>(EVENT_ID1);

                LocalTensor<float> baseFloat(TPosition::VECCALC, 3 * bytes, count);
                WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
                Cast(baseFloat, baseUb, RoundMode::CAST_NONE, length);
                WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);
                if constexpr (UnitValue) {
                    PipeBarrier<PIPE_V>();
                    MulAddDst(baseFloat, x1Ub, x2Ub, 64UL, FixedLength / 64, {1, 1, 1, 8, 4, 4});
                } else {
                    LocalTensor<float> a(TPosition::VECCALC, 5 * bytes, count);
                    LocalTensor<float> b(TPosition::VECCALC, 7 * bytes, count);
                    Cast(a, x1Ub, RoundMode::CAST_NONE, length);
                    Cast(b, x2Ub, RoundMode::CAST_NONE, length);
                    PipeBarrier<PIPE_V>();
                    Muls(a, a, value, length);
                    PipeBarrier<PIPE_V>();
                    MulAddDst(baseFloat, a, b, length);
                }
                PipeBarrier<PIPE_V>();
                Cast(baseUb, baseFloat, RoundMode::CAST_RINT, length);
            } else if constexpr (UnitValue) {
                Load(baseUb, baseGm[offset], length, aligned, copy);
                Load(x1Ub, x1Gm[offset], length, aligned, copy);
                Load(x2Ub, x2Gm[offset], length, aligned, copy);
                SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
                WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
                MulAddDst(baseUb, x1Ub, x2Ub, 64UL, FixedLength / 64, {1, 1, 1, 8, 8, 8});
            } else {
                Load(x1Ub, x1Gm[offset], length, aligned, copy);
                SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
                Load(x2Ub, x2Gm[offset], length, aligned, copy);
                Load(baseUb, baseGm[offset], length, aligned, copy);
                SetFlag<HardEvent::MTE2_V>(EVENT_ID1);
                WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
                Muls(x1Ub, x1Ub, value, length);
                WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);
                PipeBarrier<PIPE_V>();
                MulAddDst(baseUb, x1Ub, x2Ub, length);
            }
        } else {
            if (aligned) {
                DataCopy(baseUb, baseGm[offset], length);
                DataCopy(x1Ub, x1Gm[offset], length);
                DataCopy(x2Ub, x2Gm[offset], length);
            } else {
                const DataCopyPadExtParams<T> padding{false, 0, 0, 0};
                DataCopyPad(baseUb, baseGm[offset], copy, padding);
                DataCopyPad(x1Ub, x1Gm[offset], copy, padding);
                DataCopyPad(x2Ub, x2Gm[offset], copy, padding);
            }
            SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);

            if constexpr (sizeof(T) == sizeof(half)) {
                LocalTensor<float> baseFloat(TPosition::VECCALC, 3 * bytes, count);
                Cast(baseFloat, baseUb, RoundMode::CAST_NONE, length);
                if constexpr (UnitValue) {
                    PipeBarrier<PIPE_V>();
                    MulAddDst(baseFloat, x1Ub, x2Ub, 64UL, FixedLength / 64, {1, 1, 1, 8, 4, 4});
                } else {
                    LocalTensor<float> a(TPosition::VECCALC, 5 * bytes, count);
                    LocalTensor<float> b(TPosition::VECCALC, 7 * bytes, count);
                    Cast(a, x1Ub, RoundMode::CAST_NONE, length);
                    Cast(b, x2Ub, RoundMode::CAST_NONE, length);
                    PipeBarrier<PIPE_V>();
                    Muls(a, a, value, length);
                    PipeBarrier<PIPE_V>();
                    MulAddDst(baseFloat, a, b, length);
                }
                PipeBarrier<PIPE_V>();
                Cast(baseUb, baseFloat, RoundMode::CAST_RINT, length);
            } else if constexpr (UnitValue) {
                MulAddDst(baseUb, x1Ub, x2Ub, 64UL, FixedLength / 64, {1, 1, 1, 8, 8, 8});
            } else {
                Muls(x1Ub, x1Ub, value, length);
                PipeBarrier<PIPE_V>();
                MulAddDst(baseUb, x1Ub, x2Ub, length);
            }
        }

        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        if (aligned) {
            DataCopy(yGm[offset], baseUb, length);
        } else {
            DataCopyPad(yGm[offset], baseUb, copy);
        }
        if (offset + count < workLength) {
            SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
            WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
        }
    }
}

} // namespace NsAddcmul
#endif
