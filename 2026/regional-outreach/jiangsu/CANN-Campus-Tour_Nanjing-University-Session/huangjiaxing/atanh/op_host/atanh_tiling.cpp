/**
 * Copyright (c) 2026. All rights reserved.
 *
 * @file atanh_tiling.cpp
 * @brief Host-side tiling computation for the atanh operator.
 *
 * atanh is a unary element-wise operator, so the tiling only partitions the
 * flattened tensor into fixed-size blocks distributed across the AI cores.
 */
#include "atanh_tiling.h"

#include <cstdint>

namespace optiling {
namespace {

// Number of float16 elements processed per block by one core. It is a multiple
// of the f16 vector width (32) and is chosen to fit comfortably in the core's
// local memory (UB). Tune it to your device's UB capacity if needed.
constexpr uint32_t kBlockSize = 4096;

}  // namespace

bool SetAtanhTiling(AtanhTiling *tiling, uint32_t n4, uint32_t n3, uint32_t n2, uint32_t n1,
                    uint32_t coreNum) {
  if (tiling == nullptr || coreNum == 0) {
    return false;
  }
  const uint64_t totalLen = static_cast<uint64_t>(n4) * static_cast<uint64_t>(n3) *
                            static_cast<uint64_t>(n2) * static_cast<uint64_t>(n1);
  tiling->coreNum = coreNum;
  tiling->totalLen = totalLen;
  tiling->blockSize = kBlockSize;
  tiling->blockNum = static_cast<uint32_t>((totalLen + kBlockSize - 1) / kBlockSize);
  return true;
}

}  // namespace optiling
