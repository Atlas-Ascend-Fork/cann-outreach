/**
 * @file add_custom_tiling.h
 * @brief Host-side tiling declaration for the `add_custom` operator.
 */
#ifndef ADD_CUSTOM_TILING_H
#define ADD_CUSTOM_TILING_H

#include <cstdint>

#include "register/op_def_registry.h"

namespace ge {

// Tiling data shared between the host tiling and the device kernel.
// NOTE: this struct's field order and types MUST be kept identical to the
//       TilingData struct declared in op_kernel/add_custom.cpp.
struct TilingData {
    uint32_t totalSize;      // total element count of the flattened tensor
    uint32_t blockNum;       // number of AI cores participating
    uint32_t perCoreCount;   // element count per core (multiple of VECTOR_SIZE)
    uint32_t lastCoreCount;  // element count assigned to the last core
};

// Host tiling entry point for add_custom.
TilingData *AddCustomTiling(ge::TilingContext *context);

} // namespace ge

#endif // ADD_CUSTOM_TILING_H
