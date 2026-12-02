#include "tiling/tiling_api.h"
#include "register/op_impl_registry.h"
#include "log/log.h"
#include "add_custom_tiling.h"

using namespace AscendC;

// Host 侧 tiling 实现：计算切分并填充 tiling 结构
static ge::graphStatus TilingFunc(gert::TilingContext *context)
{
    auto shape = context->GetInputShape(0);
    int64_t totalLength = shape->GetStorageShape().GetShapeSize();

    const uint32_t tileLength = 4096;
    AddCustomTilingData tiling;
    tiling.totalLength = static_cast<uint32_t>(totalLength);
    tiling.tileLength = tileLength;

    context->SetBlockDim(1);
    context->SetTilingKey(0);

    auto *rawTilingData = context->GetRawTilingData();
    auto rc = memcpy_s(rawTilingData->GetData(), rawTilingData->GetCapacity(),
                      &tiling, sizeof(AddCustomTilingData));
    if (rc != EOK) {
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus InferShapeFunc(gert::InferShapeContext *context)
{
    auto shapeX = context->GetInputShape(0);
    auto shapeY = context->GetInputShape(1);
    auto shapeZ = context->GetOutputShape(0);
    *shapeZ = *shapeX;
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus InferDataTypeFunc(gert::InferDataTypeContext *context)
{
    auto dtype = context->GetInputDataType(0);
    context->SetOutputDataType(0, dtype);
    return ge::GRAPH_SUCCESS;
}

static std::string ParseOpName()
{
    return "add_custom";
}

IMPL_OP(add_custom)
    .Tiling(TilingFunc)
    .InferShape(InferShapeFunc)
    .InferDataType(InferDataTypeFunc)
    .ParseOpName(ParseOpName);
