/*!
 * \file addcmul.h
 * \brief Addcmul AIV kernel.
 */
#ifndef ADDCMUL_H
#define ADDCMUL_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "addcmul_tiling_data.h"
#include "addcmul_tiling_key.h"

namespace NsAddcmul {
using namespace AscendC;

template <typename T>
__aicore__ inline void ComputeTile(LocalTensor<T> y, LocalTensor<T> input, LocalTensor<T> x1,
                                   LocalTensor<T> x2, LocalTensor<float> f0, LocalTensor<float> f1,
                                   float value, int32_t count)
{
    if constexpr (sizeof(T) == sizeof(half)) {
        Cast(f0, x1, RoundMode::CAST_NONE, count);
        Cast(f1, x2, RoundMode::CAST_NONE, count);
        Muls(f0, f0, value, count);
        Mul(f0, f0, f1, count);
        Cast(f1, input, RoundMode::CAST_NONE, count);
        Add(f0, f1, f0, count);
        Cast(y, f0, RoundMode::CAST_RINT, count);
    } else {
        Muls(x1, x1, value, count);
        Mul(x1, x1, x2, count);
        Add(y, input, x1, count);
    }
}

#if __NPU_ARCH__ == 2201 && !defined(ASCENDC_CPU_DEBUG)
template <typename T>
__aicore__ inline void ProcessAlignedTile(GM_ADDR input, GM_ADDR x1, GM_ADDR x2, GM_ADDR y,
                                          int64_t offset, uint32_t count, float value)
{
    InitSocState();

    const uint32_t inputBytes = count * sizeof(T);
    GlobalTensor<T> inputGm, x1Gm, x2Gm, yGm;
    inputGm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(input) + offset, count);
    x1Gm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x1) + offset, count);
    x2Gm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x2) + offset, count);
    yGm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(y) + offset, count);

    LocalTensor<T> inputUb(TPosition::VECIN, 0, count);
    LocalTensor<T> x1Ub(TPosition::VECIN, inputBytes, count);
    LocalTensor<T> x2Ub(TPosition::VECIN, 2 * inputBytes, count);
    LocalTensor<T> yUb(TPosition::VECOUT, 3 * inputBytes, count);
    LocalTensor<float> f0, f1;
    if constexpr (sizeof(T) == sizeof(half)) {
        const uint32_t scratchOffset = 4 * inputBytes;
        f0 = LocalTensor<float>(TPosition::VECCALC, scratchOffset, count);
        f1 = LocalTensor<float>(TPosition::VECCALC, scratchOffset + count * sizeof(float), count);
    }

    constexpr auto event = static_cast<event_t>(0);
    DataCopy(inputUb, inputGm, count);
    DataCopy(x1Ub, x1Gm, count);
    DataCopy(x2Ub, x2Gm, count);
    SetFlag<HardEvent::MTE2_V>(event);
    WaitFlag<HardEvent::MTE2_V>(event);
    ComputeTile(yUb, inputUb, x1Ub, x2Ub, f0, f1, value, count);
    SetFlag<HardEvent::V_MTE3>(event);
    WaitFlag<HardEvent::V_MTE3>(event);
    DataCopy(yGm, yUb, count);
}
#endif

template <typename T>
class Addcmul {
    static constexpr int32_t kInputCount = 3;

public:
    __aicore__ inline void Init(GM_ADDR input, GM_ADDR x1, GM_ADDR x2, GM_ADDR y,
                               const AddcmulTilingData* tiling)
    {
        const int64_t core = GetBlockIdx();
        const int64_t extra = tiling->extraCores;
        const int64_t granule = tiling->granuleElems;
        const int64_t start = (core * tiling->groupsPerCore + (core < extra ? core : extra)) * granule;
        coreElems = (tiling->groupsPerCore + (core < extra ? 1 : 0)) * granule;
        if (core + 1 == GetBlockNum()) {
            coreElems += tiling->tailElems;
        }
        tileElems = tiling->tileElems;
        value = tiling->value;

        inputGm.SetGlobalBuffer((__gm__ T*)input + start, coreElems);
        x1Gm.SetGlobalBuffer((__gm__ T*)x1 + start, coreElems);
        x2Gm.SetGlobalBuffer((__gm__ T*)x2 + start, coreElems);
        yGm.SetGlobalBuffer((__gm__ T*)y + start, coreElems);
        pipe.InitBuffer(inputQueue, 1, kInputCount * tileElems * sizeof(T));
        pipe.InitBuffer(yQueue, 1, tileElems * sizeof(T));
        if constexpr (sizeof(T) == sizeof(half)) {
            pipe.InitBuffer(scratch0, tileElems * sizeof(float));
            pipe.InitBuffer(scratch1, tileElems * sizeof(float));
        }
    }

    __aicore__ inline void Process()
    {
        for (int64_t offset = 0; offset < coreElems; offset += tileElems) {
            const int64_t remaining = coreElems - offset;
            const int32_t count = remaining < tileElems ? remaining : tileElems;
            CopyIn(offset, count);
            Compute(count);
            CopyOut(offset, count);
        }
    }

private:
    __aicore__ inline void CopyIn(int64_t offset, int32_t count)
    {
        auto input = inputQueue.AllocTensor<T>();
        auto x1 = input[tileElems];
        auto x2 = input[2 * tileElems];
        if (count % (32 / sizeof(T)) == 0) {
            DataCopy(input, inputGm[offset], count);
            DataCopy(x1, x1Gm[offset], count);
            DataCopy(x2, x2Gm[offset], count);
        } else {
            const DataCopyExtParams copy{1, static_cast<uint32_t>(count * sizeof(T)), 0, 0, 0};
            const DataCopyPadExtParams<T> pad{false, 0, 0, T(0)};
            DataCopyPad(input, inputGm[offset], copy, pad);
            DataCopyPad(x1, x1Gm[offset], copy, pad);
            DataCopyPad(x2, x2Gm[offset], copy, pad);
        }
        // All three DMA operations precede the shared MTE2-to-Vector event.
        inputQueue.EnQue(input);
    }

    __aicore__ inline void Compute(int32_t count)
    {
        auto input = inputQueue.DeQue<T>();
        auto x1 = input[tileElems];
        auto x2 = input[2 * tileElems];
        auto y = yQueue.AllocTensor<T>();
        LocalTensor<float> f0, f1;
        if constexpr (sizeof(T) == sizeof(half)) {
            f0 = scratch0.Get<float>();
            f1 = scratch1.Get<float>();
        }
        ComputeTile(y, input, x1, x2, f0, f1, value, count);
        yQueue.EnQue(y);
        inputQueue.FreeTensor(input);
    }

    __aicore__ inline void CopyOut(int64_t offset, int32_t count)
    {
        auto y = yQueue.DeQue<T>();
        if (count % (32 / sizeof(T)) == 0) {
            DataCopy(yGm[offset], y, count);
        } else {
            const DataCopyExtParams copy{1, static_cast<uint32_t>(count * sizeof(T)), 0, 0, 0};
            DataCopyPad(yGm[offset], y, copy);
        }
        yQueue.FreeTensor(y);
    }

    TPipe pipe;
    TQue<QuePosition::VECIN, 1> inputQueue;
    TQue<QuePosition::VECOUT, 1> yQueue;
    TBuf<QuePosition::VECCALC> scratch0, scratch1;
    GlobalTensor<T> inputGm, x1Gm, x2Gm, yGm;
    int64_t coreElems = 0;
    int64_t tileElems = 0;
    float value = 1.0f;
};

template <typename T>
__aicore__ inline void RunAddcmul(GM_ADDR input, GM_ADDR x1, GM_ADDR x2, GM_ADDR y,
                                  const AddcmulTilingData* tiling)
{
#if __NPU_ARCH__ == 2201 && !defined(ASCENDC_CPU_DEBUG)
    // With no tail, the aligned tile and UB budget are guaranteed by Host Tiling.
    const int64_t core = GetBlockIdx();
    const int64_t extra = tiling->extraCores;
    const int64_t groups = tiling->groupsPerCore;
    const int64_t count = (groups + (core < extra ? 1 : 0)) * tiling->granuleElems;
    if (tiling->tailElems == 0 && count <= tiling->tileElems) {
        const int64_t offset = (core * groups + (core < extra ? core : extra)) * tiling->granuleElems;
        ProcessAlignedTile<T>(input, x1, x2, y, offset, count, tiling->value);
        return;
    }
#endif
    Addcmul<T> op;
    op.Init(input, x1, x2, y, tiling);
    op.Process();
}
} // namespace NsAddcmul
#endif
