/**
 * @file    add_custom_tiling.h
 * @brief   Tiling data structure for the add_custom operator.
 *
 * This header is shared by the host (tiling computation) and the kernel
 * (tiling consumption), as in the standard CANN custom operator template.
 */
#ifndef ADD_CUSTOM_TILING_H
#define ADD_CUSTOM_TILING_H

#include <cstdint>

#include "register/tiling_data_base.h"

/**
 * @brief Tiling parameters for add_custom, passed from host to kernel.
 *
 * The tensor is split into blocks of `blockLen` elements each; `blockCount`
 * blocks cover all `totalSize` elements (the last block may be smaller).
 */
struct AddCustomTiling : public AscendC::TilingData {
    int32_t reserved;   // reserved, keep 8-byte alignment
    int64_t totalSize;  // total element count of the tensor
    int64_t blockLen;   // elements processed per block
    int64_t blockCount; // number of blocks
};

#endif  // ADD_CUSTOM_TILING_H
