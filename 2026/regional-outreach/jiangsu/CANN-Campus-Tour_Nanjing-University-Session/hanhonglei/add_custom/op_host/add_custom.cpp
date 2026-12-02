/**
 * add_custom 算子 Host 侧实现
 * 功能: z = x + y (逐元素加法)
 * 输入: x, y, shape 为 [N1, N2], dtype 为 float16, format 为 ND
 * 输出: z, shape 与输入相同
 */

#include "add_custom_tiling.h"
#include "platform/platform_ascendc.h"
#include "register/op_def_registry.h"

using namespace ge;
using namespace gert;

namespace ops {

// 每次处理的数据量(元素个数), 这里按 32*1024 分块
constexpr uint32_t TILE_LENGTH = 32 * 1024;

/**
 * TilingFunc: 计算 Tiling 数据, 下发给 Kernel
 * 对 2 维张量 [N1, N2], 仅把元素总数与分块信息传入 Kernel
 */
static graphStatus TilingFunc(gert::TilingContext *context)
{
    AddCustomTilingData tiling;
    const gert::StorageShape *xShape = context->GetInputShape(0);
    if (xShape == nullptr) {
        return GRAPH_FAILED;
    }
    uint32_t totalLength = 1;
    for (uint32_t i = 0; i < xShape->GetStorageShape().GetDimNum(); i++) {
        totalLength *= xShape->GetStorageShape().GetDim(i);
    }

    // 计算需要的核数与每核分块数
    auto platformInfo = context->GetPlatformInfo();
    auto plat = platform_ascendc::PlatformAscendC(platformInfo);
    uint32_t coreNum = plat.GetCoreNumAiv();
    if (coreNum == 0) {
        coreNum = 1;
    }

    tiling.totalLength = totalLength;
    tiling.tileNum = (totalLength + TILE_LENGTH - 1) / TILE_LENGTH;
    tiling.blockDims = tiling.tileNum < coreNum ? tiling.tileNum : coreNum;
    if (tiling.blockDims == 0) {
        tiling.blockDims = 1;
    }

    context->SetBlockDim(tiling.blockDims);

    gert::TilingData *tilingData = context->GetRawTilingData();
    if (tilingData == nullptr) {
        return GRAPH_FAILED;
    }
    tilingData->SetDataSize(sizeof(AddCustomTilingData));
    auto ret = memcpy_s(tilingData->GetData(), tilingData->GetCapacity(),
                        &tiling, sizeof(AddCustomTilingData));
    if (ret != 0) {
        return GRAPH_FAILED;
    }
    return GRAPH_SUCCESS;
}

/**
 * InferShape: 输出 z 的 shape 与输入 x 一致
 */
static graphStatus InferShapeFunc(gert::InferenceContext *context)
{
    gert::Shape *xShape = context->GetInputShape(0);
    gert::Shape *zShape = context->GetOutputShape(0);
    if (xShape == nullptr || zShape == nullptr) {
        return ge::GRAPH_FAILED;
    }
    *zShape = *xShape;
    return ge::GRAPH_SUCCESS;
}

/**
 * InferDataType: 输出 z 的 dtype 与输入 x 一致
 */
static graphStatus InferDataTypeFunc(gert::InferDataTypeContext *context)
{
    context->SetOutputDataType(0, context->GetInputDataType(0));
    return ge::GRAPH_SUCCESS;
}

class AddCustom : public OpDef {
public:
    AddCustom();
};

/**
 * 算子定义: 2 个输入 x, y; 1 个输出 z
 */
AddCustom::AddCustom() : OpDef("AddCustom")
{
    this->Input("x")
        .DataType({ge::DT_FLOAT16})
        .Format({ge::FORMAT_ND})
        .UnknownShapeFormat({ge::FORMAT_ND});
    this->Input("y")
        .DataType({ge::DT_FLOAT16})
        .Format({ge::FORMAT_ND})
        .UnknownShapeFormat({ge::FORMAT_ND});
    this->Output("z")
        .DataType({ge::DT_FLOAT16})
        .Format({ge::FORMAT_ND})
        .UnknownShapeFormat({ge::FORMAT_ND});

    this->InferShape(InferShapeFunc);
    this->InferDataType(InferDataTypeFunc);

    this->AICore().SetTiling(TilingFunc);
    // 适配不同昇腾 AI 处理器型号
    this->AICore().AddConfig("ascend910b");
    this->AICore().AddConfig("ascend910");
    this->AICore().AddConfig("ascend310p");
}

OP_ADD(AddCustom);

}  // namespace ops
