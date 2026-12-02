#ifndef ADD_CUSTOM_TILING_H
#define ADD_CUSTOM_TILING_H

#include <cstdint>

// Shared by op_host/add_custom.cpp and op_kernel/add_custom.cpp.
// Keep this struct POD-only; it is copied verbatim into the tiling buffer.
struct AddCustomTilingData {
    uint32_t totalLength;
};

#endif  // ADD_CUSTOM_TILING_H
