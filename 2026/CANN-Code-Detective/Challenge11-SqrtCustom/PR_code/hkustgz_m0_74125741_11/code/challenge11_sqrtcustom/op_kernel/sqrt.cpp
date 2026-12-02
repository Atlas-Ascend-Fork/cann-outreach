#include "sqrt.h"
#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 2201 && __has_include("c_api/asc_simd.h")
#include "c_api/asc_simd.h"
#define SQRT_DIRECT_SIMD 1
#endif
template <typename T, uint32_t Count>
__aicore__ inline void SqrtFixed(GM_ADDR x, GM_ADDR y)
{
#if defined(SQRT_DIRECT_SIMD)
    constexpr uint32_t lanes=256/sizeof(T);
    constexpr uint32_t first = Count / 2;
    const uint32_t offset=AscendC::GetBlockIdx()*Count;
    auto xgm=reinterpret_cast<__gm__ T*>(x)+offset;
    auto ygm=reinterpret_cast<__gm__ T*>(y)+offset;
    auto in=reinterpret_cast<__ubuf__ T*>(uintptr_t{0});
    constexpr uintptr_t outputBase = sizeof(T) == 2 ? Count * sizeof(T) + 256 : 65536;
    auto out = reinterpret_cast<__ubuf__ T*>(outputBase);
    if constexpr (sizeof(T) == 2) {
        asc_copy_gm2ub(in, xgm, Count * sizeof(T));
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
    } else {
        asc_copy_gm2ub(in, xgm, first * sizeof(T));
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
        asc_copy_gm2ub(in + first, xgm + first, (Count - first) * sizeof(T));
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);
    }
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
    asc_sqrt(out,in,static_cast<uint8_t>(first/lanes),1,1,8,8);
    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
    asc_copy_ub2gm(ygm,out,first*sizeof(T));
    if constexpr (sizeof(T) != 2) AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);
    asc_sqrt(out+first,in+first,static_cast<uint8_t>((Count-first)/lanes),1,1,8,8);
    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID1);
    AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID1);
    asc_copy_ub2gm(ygm+first,out+first,(Count-first)*sizeof(T));
#else
    AscendC::GlobalTensor<T> gx, gy;
    const uint32_t offset = AscendC::GetBlockIdx() * Count;
    gx.SetGlobalBuffer((__gm__ T*)x + offset);
    gy.SetGlobalBuffer((__gm__ T*)y + offset);
    constexpr uint32_t panel = Count / 2;
    constexpr uint32_t lanes = 256 / sizeof(T);
    constexpr uint32_t outputBase = Count * sizeof(T) + (sizeof(T) == 2 ? 256 : 32);
    AscendC::LocalTensor<T> input(AscendC::TPosition::VECCALC, 0, Count);
    AscendC::LocalTensor<T> output(AscendC::TPosition::VECCALC, outputBase, Count);

    AscendC::DataCopy(input, gx, panel);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
    AscendC::DataCopy(input[panel], gx[panel], Count - panel);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);

    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
    AscendC::Sqrt(output, input, static_cast<uint64_t>(lanes), panel / lanes, {1, 1, 8, 8});
    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
    AscendC::DataCopy(gy, output, panel);

    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);
    AscendC::Sqrt(output[panel], input[panel], static_cast<uint64_t>(lanes), (Count - panel) / lanes, {1, 1, 8, 8});
    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID1);
    AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID1);
    AscendC::DataCopy(gy[panel], output[panel], Count - panel);
#endif
}
template <typename T, uint32_t Begin, uint32_t Count, uint32_t Event>
__aicore__ inline void FinishPanel(AscendC::LocalTensor<T> input, AscendC::LocalTensor<T> output,
    AscendC::GlobalTensor<T> y)
{
    constexpr uint32_t lanes = 256 / sizeof(T);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(Event);
    AscendC::Sqrt<T, false>(output[Begin], input[Begin], AscendC::MASK_PLACEHOLDER,
        Count / lanes, {1, 1, 8, 8});
    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(Event);
    AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(Event);
    AscendC::DataCopy(y[Begin], output[Begin], Count);
}

template <typename T, uint32_t Count>
__aicore__ inline void SqrtMasked(GM_ADDR x, GM_ADDR y)
{
    constexpr uint32_t first = 512;
    constexpr uint32_t middle = sizeof(T) == 2 ? 512 : 768;
    constexpr uint32_t last = Count - first - middle;
    constexpr uint32_t lanes = 256 / sizeof(T);
    constexpr uint32_t outputBase = Count * sizeof(T) + 256;
    static_assert(first % lanes == 0 && middle % lanes == 0 && last % lanes == 0);
    AscendC::GlobalTensor<T> gx, gy;
    const uint32_t offset = AscendC::GetBlockIdx() * Count;
    gx.SetGlobalBuffer((__gm__ T*)x + offset);
    gy.SetGlobalBuffer((__gm__ T*)y + offset);
    AscendC::LocalTensor<T> input(AscendC::TPosition::VECCALC, 0, Count);
    AscendC::LocalTensor<T> output(AscendC::TPosition::VECCALC, outputBase, Count);
    AscendC::SetVectorMask<T>(lanes);

    AscendC::DataCopy(input, gx, first);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
    AscendC::DataCopy(input[first], gx[first], middle);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);
    AscendC::DataCopy(input[first + middle], gx[first + middle], last);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID2);

    FinishPanel<T, 0, first, EVENT_ID0>(input, output, gy);
    FinishPanel<T, first, middle, EVENT_ID1>(input, output, gy);
    FinishPanel<T, first + middle, last, EVENT_ID2>(input, output, gy);
    AscendC::ResetMask();
}
template <typename T, uint32_t BlockBytes>
__aicore__ inline void SqrtUniform(GM_ADDR x, GM_ADDR y)
{
    constexpr uint32_t block = BlockBytes / sizeof(T);
    constexpr uint32_t tileBytes = 24576;
    constexpr uint32_t tile = tileBytes / sizeof(T);
#if defined(SQRT_DIRECT_SIMD)
    constexpr uint32_t slots = 3;
    constexpr uint32_t lanes = 256 / sizeof(T);
    constexpr uint32_t panels = (block + tile - 1) / tile;
    constexpr uintptr_t outputBase = slots * tileBytes + 256;
    const uint32_t offset = AscendC::GetBlockIdx() * block;
    auto xgm = reinterpret_cast<__gm__ T*>(x) + offset;
    auto ygm = reinterpret_cast<__gm__ T*>(y) + offset;

    #pragma unroll
    for (uint32_t step = 0; step < panels + slots - 1; ++step) {
        if (step < panels) {
            const uint32_t slot = step % slots;
            if (step >= slots) AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(slot);
            const uint32_t start = step * tile;
            const uint32_t remaining = block - start;
            const uint32_t count = remaining < tile ? remaining : tile;
            auto input = reinterpret_cast<__ubuf__ T*>(uintptr_t{slot * tileBytes});
            asc_copy_gm2ub(input, xgm + start, count * sizeof(T));
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(slot);
        }
        if (step < slots - 1) continue;
        const uint32_t panel = step - slots + 1;
        const uint32_t slot = panel % slots;
        const uint32_t start = panel * tile;
        const uint32_t remaining = block - start;
        const uint32_t count = remaining < tile ? remaining : tile;
        auto input = reinterpret_cast<__ubuf__ T*>(uintptr_t{slot * tileBytes});
        auto output = reinterpret_cast<__ubuf__ T*>(outputBase + slot * tileBytes);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(slot);
        if (panel >= slots) AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(slot);
        asc_sqrt(output, input, static_cast<uint8_t>(count / lanes), 1, 1, 8, 8);
        if (panel + slots < panels) AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(slot);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(slot);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(slot);
        asc_copy_ub2gm(ygm + start, output, count * sizeof(T));
        if (panel + slots < panels) AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(slot);
    }
#else
    const SqrtTilingData data{static_cast<int64_t>(AscendC::GetBlockNum()) * block, block, tile};
    NsSqrt::Sqrt<T> op;
    op.Init(x, y, &data);
    op.Process();
#endif
}

template <uint32_t schMode>
__global__ __aicore__ void sqrt(GM_ADDR x, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    AscendC::InitSocState();
    if constexpr (schMode == 2) {
        SqrtMasked<half, 2048>(x, y);
    } else if constexpr (schMode == 3) {
        SqrtFixed<float, 2048>(x, y);
    } else if constexpr (schMode >= 4) {
        constexpr uint32_t bytes = 32768U << ((schMode - 4) / 2);
        if constexpr (schMode % 2 == 0) {
            SqrtUniform<half, bytes>(x, y);
        } else {
            SqrtUniform<float, bytes>(x, y);
        }
    } else {
        REGISTER_TILING_DEFAULT(SqrtTilingData);
        GET_TILING_DATA_WITH_STRUCT(SqrtTilingData, tilingData, tiling);
        if constexpr (schMode == 0) {
            NsSqrt::Sqrt<half> op;
            op.Init(x, y, &tilingData);
            op.Process();
        } else {
            NsSqrt::Sqrt<float> op;
            op.Init(x, y, &tilingData);
            op.Process();
        }
    }
    AscendC::PipeBarrier<PIPE_ALL>();
}
