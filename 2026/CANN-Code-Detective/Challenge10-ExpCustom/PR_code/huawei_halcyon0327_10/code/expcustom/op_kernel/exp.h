#ifndef EXP_H
#define EXP_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "exp_tiling_data.h"
#include "exp_tiling_key.h"

namespace NsExp {
using namespace AscendC;

constexpr uint32_t ELEMENTS = 8 * 2048;
constexpr uint32_t BLOCKS = 8;

template <typename T, uint32_t Count>
__aicore__ inline void ComputeSpan(GM_ADDR x, GM_ADDR y, uint32_t offset)
{
    GlobalTensor<T> input;
    GlobalTensor<T> output;
    input.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x) + offset, Count);
    output.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(y) + offset, Count);
    LocalTensor<T> localInput(TPosition::VECIN, 0, Count);
    LocalTensor<T> localOutput(TPosition::VECOUT, Count * sizeof(T), Count);
    DataCopy(localInput, input, Count);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    AscendC::Exp(localOutput, localInput, Count);
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    DataCopy(output, localOutput, Count);
}

template <typename T>
__aicore__ inline void Compute(GM_ADDR x, GM_ADDR y)
{
    const uint32_t blocks = GetBlockNum();
    const uint32_t index = GetBlockIdx();
    if (blocks == BLOCKS) {
        constexpr uint32_t count = ELEMENTS / BLOCKS;
        ComputeSpan<T, count>(x, y, index * count);
        return;
    }

    // Other launch widths cover the same aligned spans in grid-stride order.
    for (uint32_t tile = index; tile < BLOCKS; tile += blocks) {
        constexpr uint32_t count = ELEMENTS / BLOCKS;
        ComputeSpan<T, count>(x, y, tile * count);
        if (tile + blocks < BLOCKS) PipeBarrier<PIPE_ALL>();
    }
}
} // namespace NsExp
#endif