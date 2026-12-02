#ifndef SQRT_H
#define SQRT_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "sqrt_tiling_data.h"
#include "sqrt_tiling_key.h"

namespace NsSqrt {
using namespace AscendC;
constexpr uint32_t kSmallLength = 8 * 2048;
constexpr uint32_t kSmallTile = 2048;
constexpr uint32_t kMaxTile = 16384;

template<typename T, uint32_t Capacity, bool Aligned>
__aicore__ inline void RunTile(const GlobalTensor<T>& src, const GlobalTensor<T>& dst, uint32_t count)
{
    LocalTensor<T> in(TPosition::VECIN, 0, Capacity);
    LocalTensor<T> out(TPosition::VECOUT, Capacity * sizeof(T), Capacity);
    if constexpr (Aligned) {
        DataCopy(in, src, count);
    } else {
        const DataCopyExtParams desc{1, static_cast<uint32_t>(count * sizeof(T)), 0, 0, 0};
        DataCopyPad(in, src, desc, DataCopyPadExtParams<T>{false, 0, 0, 0});
    }
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    AscendC::Sqrt(out, in, count);
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    if constexpr (Aligned) {
        DataCopy(dst, out, count);
    } else {
        const DataCopyExtParams desc{1, static_cast<uint32_t>(count * sizeof(T)), 0, 0, 0};
        DataCopyPad(dst, out, desc);
    }
}

template<typename T>
__aicore__ inline void Fixed(GM_ADDR x, GM_ADDR y)
{
    GlobalTensor<T> src, dst;
    src.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x), kSmallLength);
    dst.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(y), kSmallLength);
    const uint32_t step = GetBlockNum() * kSmallTile;
    for (uint32_t offset = GetBlockIdx() * kSmallTile; offset < kSmallLength; offset += step) {
        RunTile<T, kSmallTile, true>(src[offset], dst[offset], kSmallTile);
        if (offset + step < kSmallLength) PipeBarrier<PIPE_ALL>();
    }
}

template<typename T, uint32_t Buffers>
__aicore__ inline void RunQueued(const GlobalTensor<T>& src, const GlobalTensor<T>& dst, int64_t length)
{
    constexpr uint32_t tile = (32 * 1024) / sizeof(T);
    TPipe pipe;
    TQue<QuePosition::VECIN, 1> input;
    TQue<QuePosition::VECOUT, 1> output;
    pipe.InitBuffer(input, Buffers, tile * sizeof(T));
    pipe.InitBuffer(output, Buffers, tile * sizeof(T));
    for (int64_t offset = 0; offset < length;) {
        const uint32_t count = length - offset < tile ? static_cast<uint32_t>(length - offset) : tile;
        const uint32_t bytes = count * sizeof(T);
        const DataCopyExtParams desc{1, bytes, 0, 0, 0};
        LocalTensor<T> in = input.template AllocTensor<T>();
        if (bytes % 32 == 0) DataCopy(in, src[offset], count);
        else DataCopyPad(in, src[offset], desc, DataCopyPadExtParams<T>{false, 0, 0, 0});
        input.EnQue(in);

        in = input.template DeQue<T>();
        LocalTensor<T> out = output.template AllocTensor<T>();
        AscendC::Sqrt(out, in, count);
        output.EnQue(out);
        input.FreeTensor(in);

        out = output.template DeQue<T>();
        if (bytes % 32 == 0) DataCopy(dst[offset], out, count);
        else DataCopyPad(dst[offset], out, desc);
        output.FreeTensor(out);
        offset += count;
    }
}

template<typename T, uint32_t Tile = kMaxTile>
__aicore__ inline void Variable(GM_ADDR x, GM_ADDR y, const SqrtTilingData& data)
{
    const int64_t base = static_cast<int64_t>(GetBlockIdx()) * data.blockFactor;
    if (base >= data.totalNum) return;
    int64_t remaining = data.totalNum - base;
    if (remaining > data.blockFactor) remaining = data.blockFactor;
    GlobalTensor<T> src, dst;
    src.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x) + base, remaining);
    dst.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(y) + base, remaining);
    if (remaining > Tile) {
        RunQueued<T, 2>(src, dst, remaining);
        return;
    }
    int64_t offset = 0;
    while (remaining > 0) {
        const uint32_t count = remaining < Tile ? static_cast<uint32_t>(remaining) : Tile;
        if ((count * sizeof(T)) % 32 == 0)
            RunTile<T, Tile, true>(src[offset], dst[offset], count);
        else
            RunTile<T, Tile, false>(src[offset], dst[offset], count);
        remaining -= count;
        offset += count;
        if (remaining > 0) PipeBarrier<PIPE_ALL>();
    }
}
} // namespace NsSqrt
#endif

