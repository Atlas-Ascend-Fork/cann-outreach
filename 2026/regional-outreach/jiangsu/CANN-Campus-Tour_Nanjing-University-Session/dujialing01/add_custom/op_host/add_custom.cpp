#include "add_tiling.h"
#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"

namespace {
constexpr uint32_t CORE_NUM = 8;  // 单核处理一段数据时使用的核数上限
}

static ge::graphStatus TilingFunc(gert::TilingContext *context)
{
    AddCustomTilingData tilingData;
    const gert::StorageShape *xShape = context->GetInputShape(0);
    int32_t totalLength = 1;
    for (uint32_t i = 0; i < xShape->GetStorageShape().GetDimNum(); i++) {
        totalLength *= xShape->GetStorageShape().GetDim(i);
    }
    tilingData.set_totalLength(totalLength);

    auto platformInfo = context->GetPlatformInfo();
    auto ascendcPlatform = platform_ascendc::PlatformAscendCManager::GetInstance(platformInfo);
    uint32_t blockDim = ascendcPlatform->GetCoreNumAiv();
    blockDim = blockDim < CORE_NUM ? blockDim : CORE_NUM;

    uint32_t tileLength = totalLength / blockDim;
    // 按 32B(即 16 个 half) 对齐，保证 DataCopy 效率与正确性
    tileLength = (tileLength / 16) * 16;
    tilingData.set_tileLength(tileLength);

    context->SetBlockDim(blockDim);
    tilingData.saveToBuffer(context->GetRawTilingDataPointer(),
                            context->GetRawTilingDataSize());
    context->SetTilingDataSize(sizeof(AddCustomHostTilingData));

    size_t *usrSize = context->GetWorkspaceSizes(1);
    *usrSize = 16;  // 最小 workspace 占位
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus InferShapeFunc(gert::InferShapeContext *context)
{
    const gert::Shape *xShape = context->GetInputShape(0);
    const gert::Shape *yShape = context->GetInputShape(1);
    gert::Shape *zShape = context->GetOutputShape(0);
    if (xShape == nullptr || yShape == nullptr || zShape == nullptr) {
        return ge::GRAPH_FAILED;
    }
    if (xShape->DimNum() != yShape->DimNum()) {
        return ge::GRAPH_FAILED;
    }
    for (size_t i = 0; i < xShape->DimNum(); i++) {
        if (xShape->GetDim(i) != yShape->GetDim(i)) {
            return ge::GRAPH_FAILED;
        }
    }
    *zShape = *xShape;
    return ge::GRAPH_SUCCESS;
}

// 注册算子原型：输入 x, y (float16, ND)，输出 z
IMPL_OP(AddCustom)
    .Add()
    .Input("x")
        .ParamType(OPTIONAL)
        .DataType({ge::DT_FLOAT16})
        .Format({ge::FORMAT_ND})
    .Input("y")
        .ParamType(OPTIONAL)
        .DataType({ge::DT_FLOAT16})
        .Format({ge::FORMAT_ND})
    .Output("z")
        .ParamType(OPTIONAL)
        .DataType({ge::DT_FLOAT16})
        .Format({ge::FORMAT_ND})
    .InferShape(InferShapeFunc)
    .SetTiling(TilingFunc);
