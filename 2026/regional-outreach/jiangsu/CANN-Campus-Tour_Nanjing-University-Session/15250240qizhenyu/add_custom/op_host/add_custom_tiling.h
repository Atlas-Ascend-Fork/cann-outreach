// ---------------------------------------------------------------------------
// add_custom_tiling.h
//
// Tiling data / tiling descriptor for the AddCustom operator.
//
// This header is shared by BOTH sides of the operator:
//   - host side : add_custom_tiling.cpp fills the tiling data,
//   - kernel side: add_custom.cpp reads it back before launch.
// Keeping a single definition guarantees the two sides interpret the same
// binary layout.
// ---------------------------------------------------------------------------
#ifndef ADD_CUSTOM_TILING_H
#define ADD_CUSTOM_TILING_H

#include <cstdint>

#include "register/tiling_base.h"
#include "register/tilingdata_base.h"

namespace add_custom {

/**
 * @brief Tiling data for AddCustom.
 *
 * Serialized into the tiling buffer by the host and read by the kernel.
 */
struct AddCustomTilingData : public TilingData {
  TPipe *pipe = nullptr; ///< Pipe handle (pointing at the TilingBase pipe).
  uint32_t totalElem = 0;///< Total number of elements (N2 * N1).
  uint32_t blockDim = 0; ///< Max elements handled by one vector block.
  uint32_t blockNum = 0; ///< Total number of vector blocks.
};

/**
 * @brief Tiling descriptor for AddCustom (one instance per launch).
 */
struct AddCustomTiling : public TilingBase {
  AddCustomTilingData addCustomTilingData;
};

}  // namespace add_custom

#endif  // ADD_CUSTOM_TILING_H
