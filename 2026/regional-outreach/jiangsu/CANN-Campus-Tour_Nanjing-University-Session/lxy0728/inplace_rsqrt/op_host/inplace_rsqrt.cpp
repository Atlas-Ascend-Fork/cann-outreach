/**
 * InplaceRsqrt 算子 Host 侧实现
 *
 * 功能：对 4 维 float16（ND）张量 self 原位计算 1/sqrt(x)，结果写回 self。
 * 内容包括：
 *   1. InplaceRsqrtInferShape : 输出 Shape 推导（原位算子，输出 Shape == 输入 Shape）
 *   2. InplaceRsqrtTiling     : Tiling 数据计算（分块信息写入 tiling_data）
 *   3. OpDef 注册             : 输入/输出 self（float16, ND）、tiling 数据、Kernel 注册
 */

#include <algorithm>
#include <cstdint>
#include <vector>

#include "register/op_def_register.h"
#include "tiling/base/tiling_base.h"
#include "tiling/platform/platform_ascendc.h"

#include "inplace_rsqrt_tiling.h"

// ---------------------------------------------------------------------------
// Shape 推导
// ---------------------------------------------------------------------------
namespace ge {
namespace op_api {

class InplaceRsqrtInferShape : public InferenceShapeWithPostProcessor {
 public:
  using InferenceShapeWithPostProcessor::InferenceShapeWithPostProcessor;

  Status InferShape(TensorListACRTensor &outputs) override {
    const std::vector<int64_t> selfShape = GetInputShape(0).GetShape();

    if (selfShape.size() != static_cast<size_t>(INPLACE_RSQRT_RANK)) {
      LOG(ERROR) << "InplaceRsqrt: expect 4D shape [N4, N3, N2, N1], got rank "
                 << selfShape.size();
      return Status::FAILED;
    }
    for (const int64_t dim : selfShape) {
      if (dim <= 0) {
        LOG(ERROR) << "InplaceRsqrt: non-positive dimension in input shape";
        return Status::FAILED;
      }
    }

    // 原位算子：输出 Shape 与输入 Shape 完全一致
    outputs[0].SetShape(selfShape);
    return Status::OK;
  }
};

}  // namespace op_api
}  // namespace ge

// ---------------------------------------------------------------------------
// Tiling
// ---------------------------------------------------------------------------
namespace ops {

class InplaceRsqrtTiling : public TilingBase {
 public:
  InplaceRsqrtTiling() = default;
  ~InplaceRsqrtTiling() override = default;

  bool Init(TilingData *tilingData) override {
    auto *tiling = static_cast<InplaceRsqrtTilingData *>(tilingData);

    const auto &selfShape = GetInputShape(0);
    const auto &outShape = GetOutputShape(0);

    if (selfShape.size() != static_cast<size_t>(INPLACE_RSQRT_RANK) ||
        outShape.size() != static_cast<size_t>(INPLACE_RSQRT_RANK)) {
      LOG(ERROR) << "InplaceRsqrt: expect 4D shapes, got self rank " << selfShape.size()
                 << ", out rank " << outShape.size();
      return false;
    }

    uint64_t total = 1;
    for (int32_t i = 0; i < INPLACE_RSQRT_RANK; ++i) {
      if (selfShape[i] <= 0 || selfShape[i] != outShape[i]) {
        LOG(ERROR) << "InplaceRsqrt: inplace op requires out shape == self shape";
        return false;
      }
      total *= static_cast<uint64_t>(selfShape[i]);
    }
    if (total == 0 || total > 0xFFFFFFFFull) {
      LOG(ERROR) << "InplaceRsqrt: element count out of range: " << total;
      return false;
    }

    tiling->total = static_cast<uint32_t>(total);
    tiling->blockSize = INPLACE_RSQRT_DEFAULT_BLOCK_SIZE;
    tiling->blockNum = (tiling->total + tiling->blockSize - 1) / tiling->blockSize;
    for (int32_t i = 0; i < INPLACE_RSQRT_RANK; ++i) {
      tiling->shape[i] = static_cast<uint32_t>(selfShape[i]);
    }
    return true;
  }
};

REGISTER_TILING_BASE(InplaceRsqrt, InplaceRsqrtTiling);

// ---------------------------------------------------------------------------
// OpDef 注册：原位算子，输入与输出同名 self（float16，ND）
// ---------------------------------------------------------------------------
class InplaceRsqrt : public OpDef {
 public:
  explicit InplaceRsqrt(const char *name) : OpDef(name) {
    INPUT("self", TensorType({DataType::DT_FLOAT16})).FormatFormat(format::FORMAT_ND);
    OUTPUT("self", TensorType({DataType::DT_FLOAT16})).FormatFormat(format::FORMAT_ND);
    PARTIAL_TILING_DATA("tiling_data", InplaceRsqrtTilingData);
  }
};

REGISTER_OP(InplaceRsqrt)
    .set_memory(MemoryType::DEVICE)
    .set_origin("Ascend")
    .set_desc("InplaceRsqrt: in-place element-wise 1/sqrt(x) for a 4D float16 tensor (ND)")
    .set_kernel_addrs(KernelRef("inplace_rsqrt", KernelType::KERNEL_TYPE_VECTOR))
    .set_tiling_data("tiling_data")
    .set_infer_shape<ge::op_api::InplaceRsqrtInferShape>();

}  // namespace ops
