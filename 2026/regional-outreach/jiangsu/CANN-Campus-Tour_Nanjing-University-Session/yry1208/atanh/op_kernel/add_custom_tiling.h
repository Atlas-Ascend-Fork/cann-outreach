/**
 * @file add_custom_tiling.h
 * @brief Tiling data shared by add_custom Host and Kernel.
 *
 * This is a plain-old-data structure (standard C++ tiling style). The file lives
 * under op_kernel/ because CANN packages kernel-side headers for online builds.
 */

#ifndef ADD_CUSTOM_TILING_H
#define ADD_CUSTOM_TILING_H

#include <cstdint>

struct AddCustomTilingData {
    // Total number of elements in the 2-D input tensors, N2 * N1.
    uint32_t totalLength;
    // Number of elements in one vector tile. It is 16-element aligned and no
    // greater than 4096 for this operator.
    uint32_t tileLength;
};

#endif // ADD_CUSTOM_TILING_H
