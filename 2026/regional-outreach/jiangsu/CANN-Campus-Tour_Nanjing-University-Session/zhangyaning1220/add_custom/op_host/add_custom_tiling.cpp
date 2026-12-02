/**
 * @file add_custom_tiling.cpp
 * @brief add_custom 算子的 Host 侧 tiling 实现。
 *
 * 从输入 Shape 计算 totalLength，规划每片长度 tileLength，
 * 并写入 TilingData 传递给 Kernel。
 */
#include "add_custom_tiling.h"

#include "register/op_impl_registry.h"
#include "tiling/platform/platform_ascendc.h"

namespace optiling {

namespace {
// 每个分片的元素个数（float16 时占 8192 * 2 = 16KB UB 内存，
// 双 buffer 下输入输出共 6 个 buffer，总占用约 96KB，低于 UB 容量）
constexpr uint32_t TILE_LENGTH_DEFAULT = 8192;
constexpr uint32_t BLOCK_DIM_DEFAULT = 1;
}  // namespace

static ge::graphStatus TilingFunc(gert::TilingContext *context) {
  AddCustomTilingData tiling;

  // 计算输入张量元素总数：totalLength = N1 * N2
  const gert::StorageShape *inputShape = context->GetInputShape(0);
  uint32_t totalLength = 1;
  const uint32_t dimNum = static_cast<uint32_t>(inputShape->GetStorageShape().GetDimNum());
  for (uint32_t i = 0; i < dimNum; ++i) {
    totalLength *= static_cast<uint32_t>(inputShape->GetStorageShape().GetDim(i));
  }

  // 规划分片：每片最多 TILE_LENGTH_DEFAULT 个元素
  uint32_t tileLength = totalLength > TILE_LENGTH_DEFAULT ? TILE_LENGTH_DEFAULT : totalLength;

  tiling.set_totalLength(totalLength);
  tiling.set_tileLength(tileLength);

  context->SetBlockDim(BLOCK_DIM_DEFAULT);

  // 将 tiling 数据拷贝到 TilingContext
  tiling.SaveToBuffer(context->GetRawTilingData()->GetData(), context->GetRawTilingData()->GetCapacity());
  context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());

  return ge::GRAPH_SUCCESS;
}

}  // namespace optiling

namespace ops {
// 注册 tiling 函数：算子名 + tiling 回调
REGISTER_OP_TILING(AddCustom, optiling::TilingFunc);
}  // namespace ops
