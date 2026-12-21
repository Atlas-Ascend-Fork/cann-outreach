#ifndef RELU_KERNEL_H
#define RELU_KERNEL_H

#include "kernel_operator.h"

namespace Relu {

// Tile configuration constants.
// BUFFER_NUM: number of pipeline buffers (2 for double buffering).
// TILE_NUM: elements processed per tile iteration.
constexpr uint32_t BUFFER_NUM = 2;
constexpr uint32_t TILE_NUM = 32 * 1024;  // 32K elements per tile

// Tiling data structure shared between host and kernel.
struct ReluKernelTiling {
    uint64_t totalElements;
    uint32_t blockDim;
    uint32_t perBlockIter;
    int32_t dataType;
    int32_t format;
};

}  // namespace Relu

#endif  // RELU_KERNEL_H