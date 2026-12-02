// register_op_def.cc
// Registers the custom operator 'add_custom' with the graph engine (GE).
//
// The operator is declared with two float16 / ND inputs (x, y) and one
// float16 / ND output (z). Its host tiling function (TilingAddCustom,
// implemented in add_custom_tiling.cpp) is bound here.

#include "op_def_custom.h"
#include "register/op_def_registry.h"

#include "tiling/base/tiling_api.h"
#include "tiling/common/tiling_data.h"
#include "tiling/platform/platform.h"

#include "add_custom_tiling.h"

using namespace ge;

namespace {
// Host tiling entry, implemented in add_custom_tiling.cpp.
graph::Status TilingAddCustom(const graph::Context &context, graph::TilingData *tilingData);
}  // namespace

// ---------------------------------------------------------------------------
// add_custom : z = x + y  (element-wise)
//   inputs : x (float16, FORMAT_ND), y (float16, FORMAT_ND)
//   output : z (float16, FORMAT_ND)
//   shape  : 2-D [N2, N1]; all three tensors share the same shape
// ---------------------------------------------------------------------------
REGISTER_CUSTOM_OP(add_custom)
    .Input("x", DataType::DT_FLOAT16, TensorFormat::FORMAT_ND)
    .Input("y", DataType::DT_FLOAT16, TensorFormat::FORMAT_ND)
    .Output("z", DataType::DT_FLOAT16, TensorFormat::FORMAT_ND)
    .TilingFunc(TilingAddCustom);
