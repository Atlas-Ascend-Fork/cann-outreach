/**
 * @file    add_custom.cpp
 * @brief   add_custom 算子 Host 侧实现（CANN 8.x / Ascend C 自定义算子框架）。
 *
 * 算子定义：z = x + y（逐元素加法）
 *   输入  x : 2 维 [N2, N1]，float16，ND
 *   输入  y : 2 维 [N2, N1]，float16，ND
 *   输出  z : 2 维 [N2, N1]，float16，ND
 *
 * 本文件职责：
 *   1. 算子原型定义：Shape / DataType 推导
 *   2. Tiling 数据计算（按 AI Core 数与 tile 大小切分）
 *   3. 算子注册
 *
 * 注：不同 CANN 小版本的头文件与 API 签名略有差异，以实际安装的
 *     ascend-toolkit 为准；本实现面向 CANN 8.x 通用写法。
 */
#include <algorithm>
#include <cstdint>
#include <cstddef>

#include "common_define.h"
#include "operator.h"
#include "register/operator_register.h"
#include "register/tensor_register.h"
#include "tiling/platform.h"
#include "tiling/tiling_base.h"

#include "add_custom_tiling.h"

using namespace ge;
using namespace ge_tiling;

namespace {

constexpr char kOpName[] = "add_custom";
constexpr int32_t kInputCount = 2;    // x, y
constexpr int32_t kOutputCount = 1;   // z
constexpr int32_t kRank = 2;          // 2 维 [N2, N1]

// 每个 tile 处理的元素数上限：32KB fp16 = 16384 个元素
constexpr int32_t kTileLimit = 16384;

} // namespace

// ---------------------------------------------------------------------------
// 算子原型：Shape / DataType 推导
// ---------------------------------------------------------------------------
class AddCustom : public OpDef {
 public:
  explicit AddCustom(const char *name) : OpDef(name) {}
  ~AddCustom() override = default;

  // 属性推导：add_custom 无额外属性
  void InferenceAttr(gert::FuncStatus *ret) override {}

  /**
   * @brief Shape 推导：z 与 x 同形状 [N2, N1]，并校验 x、y 形状一致
   */
  gert::FuncStatus InferShape(const ge::ComputeLossArgs &args,
                              ge::ComputeLossOutput &output) override {
    const auto &xDesc = args.GetInputDesc(0);
    const auto &yDesc = args.GetInputDesc(1);
    const auto &xShape = xDesc.GetShape();
    const auto &yShape = yDesc.GetShape();

    // 校验：2 维 [N2, N1]
    if (xShape.GetDimNum() != kRank) {
      GE_LOG_ERROR("[add_custom] x 必须为 %d 维, 实际 %d 维",
                   kRank, xShape.GetDimNum());
      return gert::GRAPH_FAILED;
    }
    // 校验：x 与 y 形状一致
    for (int32_t i = 0; i < kRank; ++i) {
      if (xShape.GetDim(i) != yShape.GetDim(i)) {
        GE_LOG_ERROR("[add_custom] x、y 形状不一致, dim[%d]: %ld vs %ld", i,
                     xShape.GetDim(i), yShape.GetDim(i));
        return gert::GRAPH_FAILED;
      }
    }

    // z = x 的形状
    gert::Shape zShape = xShape;
    gert::TensorDesc zDesc = output.GetMutableOutputDesc(0);
    zDesc.SetShape(zShape);
    return gert::GRAPH_SUCCESS;
  }

  /**
   * @brief DataType 推导：z 与 x 同类型（float16）
   */
  gert::FuncStatus InferDataType(const ge::ComputeLossArgs &args, const size_t index,
                                 ge::ComputeLossOutput &output) override {
    const auto &xDtype = args.GetInputDesc(0).GetDataType();
    output.GetMutableOutputDesc(index).SetDataType(xDtype);
    return gert::GRAPH_SUCCESS;
  }
};

// ---------------------------------------------------------------------------
// Tiling 数据计算
// ---------------------------------------------------------------------------
/**
 * @brief 计算 tiling 数据：按 AI Core 数均分，再按 tile 大小切块
 *
 *  - blockDim    = N2 * N1（总元素数）
 *  - perCore     = ceil(blockDim / coreNum)（每核元素数）
 *  - tileLimit   = min(perCore, kTileLimit)（单 tile 元素数，受 UB 约束）
 *  - tileNum     = ceil(blockDim / tileLimit)
 *  - 每核起始偏移 tileOffset 由 Kernel 侧根据 coreId * perCore 推导
 */
gert::TilingData *AddCustomTiling(gert::TilingContext *context) {
  const auto &xShape = context->GetInputDesc(0).GetShape();
  if (xShape.GetDimNum() != kRank) {
    return nullptr;
  }
  const int64_t n2 = xShape.GetDim(0);
  const int64_t n1 = xShape.GetDim(1);
  const int32_t total = static_cast<int32_t>(n2 * n1);

  // 当前芯片的 AI Core 数
  const int32_t coreNum = static_cast<int32_t>(context->GetPipeNum());
  if (coreNum <= 0) {
    return nullptr;
  }

  const int32_t perCore = (total + coreNum - 1) / coreNum;
  const int32_t tileLimit = std::min(perCore, kTileLimit);
  const int32_t tileNum = (total + tileLimit - 1) / tileLimit;

  auto *tilingData =
      context->AllocateTilingData<optiling::AddCustomTilingData>();
  tilingData->blockDim = total;
  tilingData->tileLimit = tileLimit;
  tilingData->tileNum = tileNum;
  tilingData->tileOffset = 0;
  tilingData->basicBlockNum = 1;
  tilingData->basicBlockLimit = 1;
  return &tilingData->tiling;
}

// ---------------------------------------------------------------------------
// 算子注册
// ---------------------------------------------------------------------------
namespace {
ge::RegisterCustomOp addCustomRegistrar(
    kOpName, ge::AddCustom::DYNAMIC_REGISTER, ge::AddCustom::INFER_SHAPE,
    ge::AddCustom::INFER_DTYPE);
} // namespace
