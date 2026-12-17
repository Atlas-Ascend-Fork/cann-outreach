/*!
 * \file gelu.h
 * \brief Ascend 910B 静态 Tensor 版 tanh GELU
 */
#ifndef GELU_H
#define GELU_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "gelu_tiling_data.h"
#include "gelu_tiling_key.h"

namespace NsGelu {
using namespace AscendC;

// 910B 的 UB 分成三个 64 KiB 区域。双输入指令的两个读地址错开 8 个 32 B bank group。
constexpr uint32_t UB_REGION = 64 * 1024;
constexpr uint32_t BANK_OFFSET = 256;
constexpr uint32_t FP32_LANES = 64;
static_assert(SINGLE_TILE % FP32_LANES == 0 && SINGLE_TILE / FP32_LANES <= 255);
static_assert(2 * MAX_TILE * sizeof(float) + BANK_OFFSET <= UB_REGION);

template <typename T, bool single>
__aicore__ inline void RunTile(GM_ADDR x, GM_ADDR y, int64_t offset, uint32_t count)
{
    constexpr bool fp16 = IsSameType<T, half>::value;
    constexpr uint32_t capacity = single ? SINGLE_TILE : MAX_TILE;
    constexpr uint32_t bytes = capacity * sizeof(float);
    constexpr uint32_t halfAddr = bytes + BANK_OFFSET;
    // 单块路径使用 InitSocState 设置的全掩码，通用路径仅为整个计算链设置一次计数掩码。
    constexpr uint8_t repeats = single ? SINGLE_TILE / FP32_LANES : 1;
    const UnaryRepeatParams unary;
    const BinaryRepeatParams binary;

    GlobalTensor<T> xGm;
    GlobalTensor<T> yGm;
    xGm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x) + offset, count);
    yGm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(y) + offset, count);
    LocalTensor<T> input(TPosition::VECCALC, fp16 ? halfAddr : 0, capacity);
    LocalTensor<T> output(TPosition::VECCALC, fp16 ? halfAddr : UB_REGION, capacity);
    LocalTensor<float> xFp32(TPosition::VECCALC, 0, capacity);
    LocalTensor<float> tmp(TPosition::VECCALC, UB_REGION, capacity);
    LocalTensor<float> scaled(TPosition::VECCALC, UB_REGION + bytes + BANK_OFFSET, capacity);
    LocalTensor<float> poly(TPosition::VECCALC, 2 * UB_REGION + BANK_OFFSET, capacity);

    const DataCopyExtParams copyParams{1, static_cast<uint32_t>(count * sizeof(T)), 0, 0, 0};
    if constexpr (single) {
        DataCopy(input, xGm, SINGLE_TILE);
    } else {
        DataCopyPad(input, xGm, copyParams, DataCopyPadExtParams<T>{});
        SetMaskCount();
        SetVectorMask<float, MaskMode::COUNTER>(count);
    }
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);

    if constexpr (fp16) {
        Cast<float, half, false>(xFp32, input, RoundMode::CAST_NONE, MASK_PLACEHOLDER, repeats, {1, 1, 8, 4});
        PipeBarrier<PIPE_V>();
    }

    // (1 + tanh(z)) / 2 = 1 / (1 + exp(-2z))，将 -2z 展开成 a*x + (b*x)*x²。
    // 三条乘法只读 x，彼此无依赖，在乘加前统一同步。
    constexpr float a = -1.5957691216057308f; // -2*sqrt(2/pi)
    constexpr float b = a * 0.044715f;
    Mul<float, false>(tmp, xFp32, xFp32, MASK_PLACEHOLDER, repeats, binary);
    Muls<float, false>(scaled, xFp32, b, MASK_PLACEHOLDER, repeats, unary);
    Muls<float, false>(poly, xFp32, a, MASK_PLACEHOLDER, repeats, unary);
    PipeBarrier<PIPE_V>();
    MulAddDst<float, float, false>(poly, tmp, scaled, MASK_PLACEHOLDER, repeats, binary);
    PipeBarrier<PIPE_V>();
    Exp<float, false>(tmp, poly, MASK_PLACEHOLDER, repeats, unary);
    PipeBarrier<PIPE_V>();
    Adds<float, false>(poly, tmp, 1.0f, MASK_PLACEHOLDER, repeats, unary);
    PipeBarrier<PIPE_V>();
    Div<float, false>(tmp, xFp32, poly, MASK_PLACEHOLDER, repeats, binary);

    if constexpr (fp16) {
        PipeBarrier<PIPE_V>();
        Cast<half, float, false>(output, tmp, RoundMode::CAST_RINT, MASK_PLACEHOLDER, repeats, {1, 1, 4, 8});
    }
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    if constexpr (single) {
        DataCopy(yGm, output, SINGLE_TILE);
    } else {
        DataCopyPad(yGm, output, copyParams);
        SetMaskNorm();
        ResetMask();
    }
}

template <typename T>
__aicore__ inline void RunGeneral(GM_ADDR x, GM_ADDR y, const GeluTilingData& tiling)
{
    const int64_t start = GetBlockIdx() * tiling.blockFactor;
    const int64_t remaining = tiling.totalNum - start;
    const int64_t length = remaining < tiling.blockFactor ? remaining : tiling.blockFactor;
    const int64_t tile = tiling.ubFactor < MAX_TILE ? tiling.ubFactor : MAX_TILE;
    for (int64_t i = 0; i < length; i += tile) {
        if (i != 0) {
            // 上一轮写回结束后才能复用同一片 UB。
            SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
            WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
        }
        const int64_t count = length - i < tile ? length - i : tile;
        RunTile<T, false>(x, y, start + i, static_cast<uint32_t>(count));
    }
}
} // namespace NsGelu
#endif // GELU_H
