/**
 * @file add_custom.cpp
 * @brief AddCustom 算子 Host 侧实现：算子原型定义 + 形状/类型推导 + Tiling 入口
 *
 * 算子语义：z = x + y（逐元素相加）
 * 数据规格：x / y / z 均为 2 维张量 [N2, N1]，float16，ND 格式。
 *           逐元素算子不关心维度语义，Kernel 侧按 N2*N1 的连续内存处理。
 */

#include "add_custom_tiling.h"

#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"

namespace optiling {

/**
 * @brief Tiling 入口：从框架上下文取 shape/平台信息，算出切分参数并回填
 *
 * 本函数只做「取参数 -> 校验 -> 调用纯函数 -> 回填」四件事，
 * 具体的切分算法见 add_custom_tiling.cpp 中的 CalcAddCustomTiling。
 */
static ge::graphStatus TilingFunc(gert::TilingContext *context)
{
    // 1) 取输入 / 输出的原始 shape
    const gert::StorageShape *xShape = context->GetInputShape(0);
    const gert::StorageShape *yShape = context->GetInputShape(1);
    const gert::StorageShape *zShape = context->GetOutputShape(0);
    if (xShape == nullptr || yShape == nullptr || zShape == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const gert::Shape &xOrigin = xShape->GetOriginShape();
    const gert::Shape &yOrigin = yShape->GetOriginShape();

    // 2) 规格校验：只接受 2 维、非空、且 x/y 形状完全一致的输入（本算子不做广播）
    if (xOrigin.GetDimNum() != 2 || yOrigin.GetDimNum() != 2) {
        return ge::GRAPH_FAILED;
    }
    const int64_t dim0 = xOrigin.GetDim(0);
    const int64_t dim1 = xOrigin.GetDim(1);
    if (dim0 <= 0 || dim1 <= 0) {
        return ge::GRAPH_FAILED;
    }
    if (yOrigin.GetDim(0) != dim0 || yOrigin.GetDim(1) != dim1) {
        return ge::GRAPH_FAILED;
    }
    const uint64_t totalLength = static_cast<uint64_t>(dim0) * static_cast<uint64_t>(dim1);

    // 3) 平台核数：取 AIV（向量核）数量，拿不到时退化为单核
    uint32_t coreNum = 1;
    auto platformInfo = context->GetPlatformInfo();
    if (platformInfo != nullptr) {
        platform_ascendc::PlatformAscendC ascendcPlatform(platformInfo);
        const uint32_t aivNum = ascendcPlatform.GetCoreNumAiv();
        if (aivNum > 0) {
            coreNum = aivNum;
        }
    }

    // 4) 计算切分参数
    AddCustomTilingData tilingData{};
    uint32_t blockDim = 1;
    if (!CalcAddCustomTiling(totalLength, coreNum, tilingData, blockDim)) {
        return ge::GRAPH_FAILED;
    }
    tilingData.dim0 = static_cast<uint32_t>(dim0);
    tilingData.dim1 = static_cast<uint32_t>(dim1);

    // 5) 回填 tiling 数据
    AddCustomTilingData *tiling = context->GetTilingData<AddCustomTilingData>();
    if (tiling == nullptr) {
        return ge::GRAPH_FAILED;
    }
    *tiling = tilingData;
    gert::TilingData *rawTiling = context->GetRawTilingData();
    if (rawTiling == nullptr) {
        return ge::GRAPH_FAILED;
    }
    rawTiling->SetDataSize(sizeof(AddCustomTilingData));

    // 6) 启动核数 + workspace（逐元素加法无需额外显存）
    context->SetBlockDim(blockDim);
    size_t *workspaces = context->GetWorkspaceSizes(1);
    if (workspaces == nullptr) {
        return ge::GRAPH_FAILED;
    }
    workspaces[0] = 0;
    return ge::GRAPH_SUCCESS;
}

}  // namespace optiling

namespace ge {

/**
 * @brief 形状推导：逐元素算子输出与输入同形状
 */
static ge::graphStatus InferShape(gert::InferShapeContext *context)
{
    const gert::Shape *xShape = context->GetInputShape(0);
    if (xShape == nullptr) {
        return ge::GRAPH_FAILED;
    }
    gert::Shape *zShape = context->GetOutputShape(0);
    if (zShape == nullptr) {
        return ge::GRAPH_FAILED;
    }
    *zShape = *xShape;
    return ge::GRAPH_SUCCESS;
}

/**
 * @brief 数据类型推导：输出与输入同 dtype（本算子固定 float16）
 */
static ge::graphStatus InferDataType(gert::InferDataTypeContext *context)
{
    const ge::DataType xDtype = context->GetInputDataType(0);
    context->SetOutputDataType(0, xDtype);
    return ge::GRAPH_SUCCESS;
}

}  // namespace ge

namespace ops {

/**
 * @brief AddCustom 算子原型：2 输入 1 输出，float16 / ND
 */
class AddCustom : public OpDef {
public:
    explicit AddCustom(const char *name) : OpDef(name)
    {
        this->Input("x")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND})
            .AutoContiguous();
        this->Input("y")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND})
            .AutoContiguous();
        this->Output("z")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND})
            .AutoContiguous();

        this->SetInferShape(ge::InferShape).SetInferDataType(ge::InferDataType);

        // Tiling 与 AI Core 配置：本算子按 Ascend910B 系列（dav-2201）编写
        this->AICore().SetTiling(optiling::TilingFunc);
        this->AICore().AddConfig("ascend910b");
    }
};

OP_ADD(AddCustom);

}  // namespace ops
