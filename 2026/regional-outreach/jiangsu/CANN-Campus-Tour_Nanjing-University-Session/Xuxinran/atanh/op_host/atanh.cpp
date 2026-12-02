#include "atanh_tiling.h"

#include <cmath>

#include "graph/types.h"
#include "log/log.h"
#include "register/op_def_registry.h"

namespace optiling {
constexpr uint32_t DEFAULT_BLOCK_DIM = 8;   // 默认使用 8 个 AI Core
constexpr uint32_t TILE_NUM_PER_CORE = 8;  // 每个 Core 内部再分 8 片，便于双缓冲流水
constexpr uint32_t FP16_ALIGN_NUM = 16;    // float16 下 32B 对齐所需的最小元素数

static uint32_t AlignUp(uint32_t value, uint32_t align) {
  return (value + align - 1) / align * align;
}

static ge::graphStatus AtanhTilingFunc(gert::TilingContext *context) {
  OP_LOGD("Atanh", "Enter AtanhTilingFunc.");

  const gert::StorageShape *xShape = context->GetInputShape(0);
  if (xShape == nullptr) {
    OP_LOGE("Atanh", "Input shape is null.");
    return ge::GRAPH_FAILED;
  }

  // ND 格式：4 维 shape [N4, N3, N2, N1] 按元素总数平铺处理
  uint32_t totalLength = 1;
  const auto &shape = xShape->GetStorageShape();
  OP_CHECK_IF(shape.GetDimNum() != 4,
              OP_LOGE("Atanh", "Input dim num must be 4, got %zu.", shape.GetDimNum()),
              return ge::GRAPH_FAILED);
  for (size_t i = 0; i < shape.GetDimNum(); ++i) {
    totalLength *= static_cast<uint32_t>(shape.GetDim(i));
  }

  // 按 Core 数均分，向上取整保证覆盖全部元素
  uint32_t blockDim = DEFAULT_BLOCK_DIM;
  uint32_t blockLength = (totalLength + blockDim - 1) / blockDim;
  // 分片大小再做 32B 对齐（float16 为 16 个元素），便于矢量指令搬运
  uint32_t tileLength = AlignUp((blockLength + TILE_NUM_PER_CORE - 1) / TILE_NUM_PER_CORE, FP16_ALIGN_NUM);
  uint32_t lastTileLength = (blockLength % tileLength == 0) ? tileLength : (blockLength % tileLength);
  uint32_t tileNum = (blockLength + tileLength - 1) / tileLength;

  AtanhTilingData tiling;
  tiling.set_totalLength(totalLength);
  tiling.set_blockDim(blockDim);
  tiling.set_blockLength(blockLength);
  tiling.set_tileNum(tileNum);
  tiling.set_tileLength(tileLength);
  tiling.set_lastTileLength(lastTileLength);

  context->SetBlockDim(blockDim);
  context->SetTilingKey(0);

  const size_t tilingSize = tiling.GetDataSize();
  auto *rawTilingData = context->GetRawTilingData();
  OP_CHECK_IF(rawTilingData == nullptr, OP_LOGE("Atanh", "Raw tiling data is null."),
              return ge::GRAPH_FAILED);
  OP_CHECK_IF(rawTilingData->GetDataSize() < tilingSize,
              OP_LOGE("Atanh", "Tiling data buffer is too small."),
              return ge::GRAPH_FAILED);
  tiling.SaveToBuffer(rawTilingData->GetData(), rawTilingData->GetDataSize());
  return ge::GRAPH_SUCCESS;
}
}  // namespace optiling

namespace ops {
class AtanhOp : public OpDef {
 public:
  explicit AtanhOp(const char *name) : OpDef(name) {
    this->Input("x")
        .ParamType(REQUIRED)
        .DataType({ge::DT_FLOAT16})
        .Format({ge::FORMAT_ND})
        .UnknownShapeFormat({ge::FORMAT_ND});
    this->Output("y")
        .ParamType(REQUIRED)
        .DataType({ge::DT_FLOAT16})
        .Format({ge::FORMAT_ND})
        .UnknownShapeFormat({ge::FORMAT_ND});
    this->AICore().SetTiling(optiling::AtanhTilingFunc);
    this->AICore().AddConfig("ascend910b");
    this->AICore().AddConfig("ascend910");
  }
};

OP_ADD(AtanhOp);
}  // namespace ops
