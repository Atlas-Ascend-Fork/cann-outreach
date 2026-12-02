#ifndef ADD_CUSTOM_TILING_H
#define ADD_CUSTOM_TILING_H

#include "acl/acl.h"

#define TILING_DATA_STRUCT_NUM 1

/**
 * Tiling data structure, passed from Host to Device (Kernel).
 * Keep POD, aligned, and consistent with the Kernel side.
 */
struct AddCustomTilingData {
    uint32_t totalLength;  // total element count of tensor
    uint32_t tileLength;   // elements handled per iteration (multiple of 8 for fp16)
    uint32_t blockNum;     // number of core blocks
    uint32_t formerLength; // element count of former (front) blocks
    uint32_t tailLength;   // element count of tail block
};

#endif  // ADD_CUSTOM_TILING_H
