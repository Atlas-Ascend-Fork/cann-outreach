/**
 * add_custom 算子 Host 侧实现
 * 功能：算子注册、shape 推导、tiling 计算与 kernel 入口参数下发
 */
#include "add_custom_tiling.h"
#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"

using namespace ge;
namespace ge {
graphStatus UnRegisterOptimize() { return GRAPH_SUCCESS; }
}  // namespace ge

namespace optiling {

static const uint32_t BLOCK_DIM = 24;          // 使用的 AI Core 数量
static const uint32_t TILE_NUM_DEFAULT = 8;    // 单核内默认分片数

static ge::graphStatus TilingFunc(gert::TilingContext* context) {
    TilingData* tiling = context->GetTilingData<TilingData>();
    if (tiling == nullptr) {
        return ge::GRAPH_FAILED;
    }

    const gert::StorageShape* xShape = context->GetInputShape(0);
    if (xShape == nullptr) {
        return ge::GRAPH_FAILED;
    }
    // 形状为 2 维 [N2, N1]，元素总数为 N2 * N1
    uint32_t totalLength = xShape->GetStorageShape().GetShapeSize();
    uint32_t tileNum = TILE_NUM_DEFAULT;

    tiling->set_totalLength(totalLength);
    tiling->set_tileNum(tileNum);

    context->SetBlockDim(BLOCK_DIM);

    // 以二进制方式区分不同 tiling 分支，与 kernel 侧 TILING_KEY_IS(1) 对应
    context->SetTilingKey(1);

    return ge::GRAPH_SUCCESS;
}
}  // namespace optiling

namespace ge {
// 算子 shape 推导：z 与 x 的 shape 完全一致
static graphStatus InferShapeFunc(InferShapeContext* context) {
    const gert::Shape* xShape = context->GetInputShape(0);
    gert::Shape* zShape = context->GetOutputShape(0);
    if (xShape == nullptr || zShape == nullptr) {
        return GRAPH_FAILED;
    }
    *zShape = *xShape;
    return GRAPH_SUCCESS;
}

// 算子数据类型推导：z 的 dtype 与 x 一致，均为 float16
static graphStatus InferDataTypeFunc(InferDataTypeContext* context) {
    context->SetOutputDataType(0, context->GetInputDataType(0));
    return GRAPH_SUCCESS;
}
}  // namespace ge

namespace ops {
// 注册算子：两个 float16 输入 x、y，一个输出 z，均为 ND 格式
static std::shared_ptr<OperatorDef> AddCustomDef() {
    auto opDef = OP_DEF(AddCustom);
    opDef.Input("x").DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
    opDef.Input("y").DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
    opDef.Output("z").DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
    opDef.Attr<uint32_t>("tileNum");
    return std::static_pointer_cast<OperatorDef>(opDef.Build());
}
}  // namespace ops

namespace optiling {
static RegisterOpDef reg("AddCustom", ops::AddCustomDef());
}  // namespace optiling

IMPL_OP(AddCustom)
    .InferShape(InferShapeFunc)
    .InferDataType(InferDataTypeFunc);

namespace optiling {
static RegisterTilingFunc<AddCustom> tilingRegister(TilingFunc);
}  // namespace optiling
