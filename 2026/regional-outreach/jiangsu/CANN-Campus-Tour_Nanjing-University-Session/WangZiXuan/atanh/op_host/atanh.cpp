/**
 * atanh 算子 Host 侧实现：算子注册 + Tiling 计算。
 *
 * 输入 x : float16, 4 维 [N4, N3, N2, N1], ND
 * 输出 y : float16, 同输入 Shape, ND
 * 功能   : y = atanh(x) = 0.5 * ln((1 + x) / (1 - x))，要求 |x| < 1
 */
#include "atanh_tiling.h"

#include <cstdint>

#include "register/op_def_registry.h"

namespace optiling {

constexpr uint32_t MAX_BLOCK_DIM = 32;   // 最大并行核数
constexpr uint32_t TILE_LENGTH = 4096;   // 核内单次计算的元素个数
constexpr uint32_t ALIGN_NUM = 16;       // float16 向量对齐元素个数（32B / 2B）

static ge::graphStatus TilingFunc(gert::TilingContext *context) {
  // 1. 计算输入总元素个数（4 维 ND：N4 * N3 * N2 * N1）
  auto shape = context->GetInputShape(0);
  uint64_t totalLength = 1;
  for (size_t i = 0; i < shape->GetStorageShape().GetDimNum(); ++i) {
    totalLength *= static_cast<uint64_t>(shape->GetStorageShape().GetDim(i));
  }

  // 2. 计算切分：核数、每核数据量、每 Tile 数据量
  uint32_t blockDim =
      static_cast<uint32_t>((totalLength + ALIGN_NUM - 1) / ALIGN_NUM);
  blockDim = blockDim > MAX_BLOCK_DIM ? MAX_BLOCK_DIM : blockDim;
  if (blockDim == 0) {
    blockDim = 1;
  }

  uint32_t chunkLength =
      static_cast<uint32_t>((totalLength + blockDim - 1) / blockDim);
  chunkLength = (chunkLength + ALIGN_NUM - 1) / ALIGN_NUM * ALIGN_NUM;
  if (chunkLength == 0) {
    chunkLength = ALIGN_NUM;
  }

  AtanhTilingData tiling;
  tiling.totalLength = static_cast<uint32_t>(totalLength);
  tiling.chunkLength = chunkLength;
  tiling.tileLength = TILE_LENGTH;
  tiling.tileNum = (chunkLength + TILE_LENGTH - 1) / TILE_LENGTH;

  // 3. 下发 Tiling 数据与核数
  context->SetBlockDim(blockDim);
  tiling.SaveToBuffer(context->GetRawTilingData()->GetData(),
                      context->GetRawTilingData()->GetCapacity());
  context->GetRawTilingData()->SetDataSize(sizeof(AtanhTilingData));
  return ge::GRAPH_SUCCESS;
}
}  // namespace optiling

namespace ops {

class Atanh : public OpDef {
 public:
  Atanh(const char *name) : OpDef(name) {
    this->Input("x")
        .ParamType(REQUIRED)
        .DataType({ge::DT_FLOAT16})
        .Format({ge::FORMAT_ND})
        .UnknownShapeDataType({ge::DT_FLOAT16})
        .UnknownShapeFormat({ge::FORMAT_ND});
    this->Output("y")
        .ParamType(REQUIRED)
        .DataType({ge::DT_FLOAT16})
        .Format({ge::FORMAT_ND})
        .UnknownShapeDataType({ge::DT_FLOAT16})
        .UnknownShapeFormat({ge::FORMAT_ND});
    this->AICore().SetTiling(optiling::TilingFunc);
  }
};

REGISTER_OP(Atanh);

}  // namespace ops
