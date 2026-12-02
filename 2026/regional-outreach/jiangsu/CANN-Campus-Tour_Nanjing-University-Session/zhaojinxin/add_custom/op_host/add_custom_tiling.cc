/*
 * add_custom_tiling.cc
 *
 * Host-side tiling function for the add_custom operator. It is registered
 * with REGISTER_TILING_DATA_PLUGINS_V2 and invoked by GE before launching
 * the kernel. The registered tiling name (AddCustomTiling) must match the
 * "tiling_name" field in op_def/add_custom.json.
 */
#include "register/tiling_register.h"
#include "tiling/base/tiling_data_base.h"
#include "tiling/platform/platform_ascendc.h"

#include "add_custom_tiling.h"

using namespace ge;
using namespace ge::platform;

namespace {
// Elements processed per vector tile (fp16): 4096 * 2B = 8KB per tensor.
// Three buffers (x, y, z) = 24KB, comfortably within a single AI core's
// 256KB Unified Buffer (UB).
constexpr uint32_t kVectorTileSize = 4096;
}  // namespace

AddCustomTiling *AddCustomTilingFunc(TilingContext *context) {
  const ge::Tensor *z = context->GetOutputTensor(0);

  AddCustomTiling *tiling = context->AllocTilingData<AddCustomTiling>();

  // Total number of valid elements, taken from the output shape (2D: n2 * n1).
  const ge::Shape *zShape = z->GetShape();
  const int32_t dims = zShape->GetDims();
  uint32_t totalSize = 1;
  for (int32_t i = 0; i < dims; ++i) {
    totalSize *= static_cast<uint32_t>(zShape->GetDim(i));
  }

  tiling->totalSize = totalSize;
  tiling->vectorTileSize = kVectorTileSize;

  return tiling;
}

// Register the tiling function. The template argument (AddCustomTiling) must
// match "tiling_name" in the op_def JSON.
REGISTER_TILING_DATA_PLUGINS_V2(AddCustomTiling) {
  return [](TilingContext *context) -> void * {
    return AddCustomTilingFunc(context);
  };
}
