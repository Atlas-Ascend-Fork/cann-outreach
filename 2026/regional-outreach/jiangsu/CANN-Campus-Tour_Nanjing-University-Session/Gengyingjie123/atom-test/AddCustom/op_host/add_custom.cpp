// add_custom Host 侧实现：算子原型注册、InferShape/InferDataType、Tiling
//
// 算子原型（OpType: AddCustom）：
//   输入 x: 2 维 [N2, N1], float16, ND
//   输入 y: 2 维 [N2, N1], float16, ND
//   输出 z: 2 维 [N2, N1], float16, ND
//   语义: z = x + y（逐元素加法）

#include "../op_kernel/add_custom_tiling.h"
#include "register/op_def_registry.h"

namespace optiling {

// 启用的核（AI Core）数量
const uint32_t NUM_BLOCKS = 8;
// 每个核上数据分块个数
const uint32_t TILE_NUM = 8;

static ge::graphStatus TilingFunc(gert::TilingContext *context)
{
  // 总计算数据量（元素个数）= N2 * N1
  uint32_t totalLength = context->GetInputShape(0)->GetOriginShape().GetShapeSize();
  context->SetSimdNumBlocks(NUM_BLOCKS);

  AddCustomTilingData *tiling = context->GetTilingData<AddCustomTilingData>();
  tiling->totalLength = totalLength;
  tiling->tileNum = TILE_NUM;

  // 本算子不需要额外 workspace
  size_t *currentWorkspace = context->GetWorkspaceSizes(1);
  currentWorkspace[0] = 0;

  return ge::GRAPH_SUCCESS;
}
}  // namespace optiling

namespace ge {

// 输出 shape = 输入 x 的 shape
static graphStatus InferShape(gert::InferShapeContext *context)
{
  const gert::Shape *xShape = context->GetInputShape(0);
  gert::Shape *zShape = context->GetOutputShape(0);
  *zShape = *xShape;
  return GRAPH_SUCCESS;
}

// 输出数据类型 = 输入数据类型
static graphStatus InferDataType(gert::InferDataTypeContext *context)
{
  const auto inputDataType = context->GetInputDataType(0);
  context->SetOutputDataType(0, inputDataType);
  return ge::GRAPH_SUCCESS;
}
}  // namespace ge

namespace ops {

// 算子原型注册
class AddCustom : public OpDef {
 public:
  explicit AddCustom(const char *name) : OpDef(name)
  {
    this->Input("x").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
    this->Input("y").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
    this->Output("z").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});

    this->SetInferShape(ge::InferShape).SetInferDataType(ge::InferDataType);
    this->AICore()
        .SetTiling(optiling::TilingFunc)
        // 请替换为实际构建的 AI 处理器系列，且需与顶层 CMake 的 ASCEND_SOC_SERIES 保持一致
        .AddConfig("ascendxxx");
  }
};

OP_ADD(AddCustom);
}  // namespace ops
