#ifndef ADD_CUSTOM_TILING_H
#define ADD_CUSTOM_TILING_H

#include <stdint.h>

// Shared binary layout for the host and device compilers.
struct AddCustomTilingData {
    uint64_t elementCount;
};

#endif
