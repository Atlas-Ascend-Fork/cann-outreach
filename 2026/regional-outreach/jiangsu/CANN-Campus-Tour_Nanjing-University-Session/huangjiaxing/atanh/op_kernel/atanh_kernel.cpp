/**
 * Copyright (c) 2026. All rights reserved.
 *
 * @file atanh_kernel.cpp
 * @brief Kernel-side (AscendC) implementation of the atanh operator.
 *
 * Computes the element-wise hyperbolic arctangent (atanh) of a float16 tensor
 * in ND layout. The flattened tensor is partitioned into fixed-size blocks that
 * are distributed across the AI cores; each block is loaded from global memory
 * into local memory, processed by the vector Atanh operation, and stored back.
 */
#include "kernel_operator.h"

#include <cstdint>

#include "atanh_tiling.h"

namespace {
using namespace AscendC;

// Kernel main body.
__aicore__ inline void AtanhKernel(GM_ADDR self, GM_ADDR out, const optiling::AtanhTiling &tiling) {
  // Local memory queues and buffers.
  TQue<QueMode::BLOCKING> inQue;
  TQue<QueMode::BLOCKING> outQue;
  LocalTensor<TileF16> inLocal = AllocTensor<TileF16>();
  LocalTensor<TileF16> outLocal = AllocTensor<TileF16>();

  const uint32_t coreIdx = static_cast<uint32_t>(GetCoreIdx());

  // Interleaved partition of the data blocks across the AI cores.
  for (uint32_t block = coreIdx; block < tiling.blockNum; block += tiling.coreNum) {
    const uint32_t offset = block * tiling.blockSize;
    uint32_t len = static_cast<uint32_t>(tiling.totalLen - offset);
    if (len > tiling.blockSize) {
      len = tiling.blockSize;
    }
    if (len == 0) {
      break;
    }

    // Load a block from global memory into local memory.
    DataCopy(inQue, self, len);
    inQue.WaitForFront();

    // Element-wise hyperbolic arctangent (vector math).
    Atanh(outLocal, inLocal, len);

    // Store the result from local memory back to global memory.
    DataCopy(outQue, out, len);
    outQue.WaitForFront();
  }
}

}  // namespace

// Kernel entry point (invoked once per AI core by the CANN runtime).
extern "C" __aicore__ void atanh(GM_ADDR self, GM_ADDR out, GM_ADDR tilingData) {
  const auto *tiling = reinterpret_cast<const optiling::AtanhTiling *>(tilingData);
  AtanhKernel(self, out, *tiling);
}
