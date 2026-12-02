#pragma once

#include "kernel_tiles.h"

extern "C" __global__ __aicore__ void add_custom(GM_ADDR x, GM_ADDR y, GM_ADDR z,
                                                  uint64_t count)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    AscendC::TPipe pipe;
    AscendC::TQue<AscendC::QuePosition::VECIN, 1> xBuffer, yBuffer;
    AscendC::TQue<AscendC::QuePosition::VECOUT, 1> zBuffer;
    pipe.InitBuffer(xBuffer, 1, tiles::kElements * sizeof(half));
    pipe.InitBuffer(yBuffer, 1, tiles::kElements * sizeof(half));
    pipe.InitBuffer(zBuffer, 1, tiles::kElements * sizeof(half));

    AscendC::GlobalTensor<half> xGm, yGm, zGm;
    xGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(x), count);
    yGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(y), count);
    zGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(z), count);
    auto xLocal = xBuffer.AllocTensor<half>();
    auto yLocal = yBuffer.AllocTensor<half>();
    auto zLocal = zBuffer.AllocTensor<half>();

    const uint64_t step = static_cast<uint64_t>(AscendC::GetBlockNum()) * tiles::kElements;
    for (uint64_t offset = static_cast<uint64_t>(AscendC::GetBlockIdx()) * tiles::kElements;
         offset < count; offset += step) {
        const uint32_t n = tiles::SizeAt(offset, count);
        tiles::Read(xLocal, xGm[offset], n);
        tiles::Read(yLocal, yGm[offset], n);
        tiles::Wait<AscendC::HardEvent::MTE2_V>(pipe);
        AscendC::Add(zLocal, xLocal, yLocal, n);
        tiles::Wait<AscendC::HardEvent::V_MTE3>(pipe);
        tiles::Write(zGm[offset], zLocal, n);
        tiles::Wait<AscendC::HardEvent::MTE3_S>(pipe);
    }
    xBuffer.FreeTensor(xLocal);
    yBuffer.FreeTensor(yLocal);
    zBuffer.FreeTensor(zLocal);
}
