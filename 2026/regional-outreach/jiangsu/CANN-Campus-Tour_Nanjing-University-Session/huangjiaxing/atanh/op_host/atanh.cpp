/**
 * Copyright (c) 2026. All rights reserved.
 *
 * @file atanh.cpp
 * @brief Host-side definition and registration of the atanh operator.
 *
 * Declares the operator signature (one float16 ND input `self`, one float16 ND
 * output `out`), implements output shape inference (identity, 4-D) and tiling
 * computation, and registers the operator with the CANN framework.
 */
#include "register/op_def.h"
#include "register/op_def_api.h"

#include <cstdint>

#include "atanh_tiling.h"

namespace ge {

namespace {

// Every operand must be 4-dimensional: [N4, N3, N2, N1].
constexpr uint32_t kNumDims = 4;

// Shape inference: the output has exactly the same shape as the input
// (unary element-wise operator).
Status InferShape(const ShapeManager &inShapeManager, ShapeManager &outShapeManager) {
  Shape selfShape;
  const Status ret = inShapeManager.GetInputShapeByIndex(0, selfShape);
  if (ret != GRAPH_SUCCESS) {
    return ret;
  }
  if (selfShape.GetDimNum() != kNumDims) {
    GE_LOGE("atanh", "Input must be 4-dimensional, got %d.", selfShape.GetDimNum());
    return GRAPH_FAILED;
  }
  const Shape outShape = selfShape;
  return outShapeManager.SetOutputShapeByIndex(0, outShape);
}

// Tiling: compute the block partitioning and fill the tiling data passed to
// the kernel.
Status InferTiling(gert::TilingContext *context, void *tiling) {
  if (context == nullptr || tiling == nullptr) {
    return GRAPH_FAILED;
  }
  Shape selfShape;
  const Status ret = context->GetInShapeByIndex(0, selfShape);
  if (ret != GRAPH_SUCCESS) {
    return ret;
  }
  const uint32_t coreNum = context->GetBlockDim();
  optiling::AtanhTiling tilingData;
  const bool ok = optiling::SetAtanhTiling(&tilingData, selfShape.GetDim(0), selfShape.GetDim(1),
                                           selfShape.GetDim(2), selfShape.GetDim(3), coreNum);
  if (!ok) {
    GE_LOGE("atanh", "Tiling computation failed.");
    return GRAPH_FAILED;
  }
  *reinterpret_cast<optiling::AtanhTiling *>(tiling) = tilingData;
  return GRAPH_SUCCESS;
}

}  // namespace

// Operator class required by OP_CREATE.
class AtanhOp : public OpDef {
 public:
  explicit AtanhOp(const char *name) : OpDef(name) {}
  ~AtanhOp() override = default;
};

// Register the operator with the CANN framework.
REGISTER_OP("atanh")
    .INPUT("self")
        .FORMAT(FORMAT_ND)
        .DTYPE(DT_FLOAT16)
        .SetOptional(false)
    .OUTPUT("out")
        .FORMAT(FORMAT_ND)
        .DTYPE(DT_FLOAT16)
        .SetOptional(false)
    .SET_KERNEL_SCHEDULING(KERNEL_SCHEDULE_CORE)
    .INFER_SHAPE(InferShape)
    .INFER_TILING(InferTiling)
    .OP_CREATE(AtanhOp);

}  // namespace ge
