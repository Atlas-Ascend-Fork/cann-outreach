#include <string>
#include "register/op_impl_registry.h"
#include "tiling/tiling_api.h"
#include "utils/log.h"
#include "add_custom_tiling.h"

using namespace ge;
namespace optiling {

static constexpr int32_t INDEX_X = 0;
static constexpr int32_t INDEX_Y = 1;
static constexpr int32_t INDEX_Z = 0;
static constexpr int32_t DIM_NUM = 2;

static ge::graphStatus InferShape(gert::InferShapeContext *context)
{
    const gert::Shape *xShape = context->GetInputShape(INDEX_X);
    const gert::Shape *yShape = context->GetInputShape(INDEX_Y);
    gert::Shape *zShape = context->GetOutputShape(INDEX_Z);
    *zShape = *xShape;

    if (xShape->GetDimNum() != DIM_NUM || yShape->GetDimNum() != DIM_NUM ||
        xShape->GetDim(0) != yShape->GetDim(0) || xShape->GetDim(1) != yShape->GetDim(1)) {
        OP_LOGE(context->GetOpName(),
            "add_custom only supports 2D inputs with identical shapes.");
        return GRAPH_FAILED;
    }
    return GRAPH_SUCCESS;
}

static ge::graphStatus InferDataType(gert::InferDataTypeContext *context)
{
    const gert::DataType xType = context->GetInputDataType(INDEX_X);
    context->SetOutputDataType(INDEX_Z, xType);
    return GRAPH_SUCCESS;
}

static ge::graphStatus TilingFunc(gert::TilingContext *context)
{
    return AddCustomTilingInfo::TilingFunc(context);
}

static ge::graphStatus AddCustomCheck(ge::OpDef *opDef)
{
    OP_TILING_CHECK(opDef == nullptr, OP_LOGE("add_custom", "Invalid opDef."), return GRAPH_FAILED);
    return GRAPH_SUCCESS;
}

static ge::graphStatus AddCustomCompileInterface(gert::OpDef *opDef, ge::OpAttrMap *attrMap)
{
    return AddCustomCheck(opDef);
}

ge::graphStatus AddCustomOpInfoInit(ge::OpDef *opDef)
{
    opDef->RegisterOpInferShapeFunc(InferShape);
    opDef->RegisterOpInferDataTypeFunc(InferDataType);
    opDef->RegisterOpTilingFunc(TilingFunc);
    return GRAPH_SUCCESS;
}

}  // namespace optiling