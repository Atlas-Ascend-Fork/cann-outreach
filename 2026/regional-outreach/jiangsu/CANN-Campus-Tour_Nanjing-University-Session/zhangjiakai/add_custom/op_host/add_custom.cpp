/**
 * @file add_custom.cpp
 * @brief 自定义算子 AddCustom 的 Host 侧实现
 *
 * 功能：对两个 shape 相同的 float16 张量 x、y 执行逐元素加法，输出 z = x + y。
 * 数据格式：ND（本文档约定 2 维，如 [N2, N1]）。
 *
 * 本文件包含：
 *   1. Tiling 实现（TilingFunc）：计算并行核数 blockDim 与分片长度 tileLength，
 *      并写入 tiling data 传递给 Kernel 侧；
 *   2. Shape/DataType 推导函数；
 *   3. 算子注册（OpDef）。
 */
#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"

#include <cstring>

namespace optiling {

// 每次 UB 内处理的最多元素个数（fp16: 8192 * 2B = 16KB）
constexpr uint32_t TILE_LENGTH_MAX = 8192U;
// fp16 下 32B 对应的元素个数（GM 读写按 32B 对齐）
constexpr uint32_t ALIGN_NUM = 16U;

/**
 * @brief Tiling 函数：由算子框架在编译/执行前调用
 *
 * tiling data 布局（Kernel 侧按同样顺序读取）：
 *   [0] totalLength : 张量总元素个数
 *   [1] tileLength  : 单次搬入 UB 的元素个数（ALIGN_NUM 对齐）
 */
static ge::graphStatus TilingFunc(gert::TilingContext* context)
{
    if (context->GetInputTensor(0) == nullptr) {
        return ge::GRAPH_FAILED;
    }
    uint32_t totalLength = static_cast<uint32_t>(context->GetInputTensor(0)->GetShapeSize());

    // 获取当前平台 Vector（AIV）核数，确定并行度
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    uint32_t coreNum = ascendcPlatform.GetCoreNumAiv();
    if (coreNum == 0U) {
        coreNum = 1U;
    }
    uint32_t blockDim = (totalLength < coreNum) ? ((totalLength == 0U) ? 1U : totalLength) : coreNum;
    context->SetBlockDim(blockDim);

    // 计算单个 AI Core 处理的元素个数及 tile 分片长度（16 对齐）
    uint32_t perCore = (totalLength + blockDim - 1U) / blockDim;
    uint32_t tileLength = (perCore < TILE_LENGTH_MAX)
                              ? (((perCore + ALIGN_NUM - 1U) / ALIGN_NUM) * ALIGN_NUM)
                              : TILE_LENGTH_MAX;
    if (tileLength == 0U) {
        tileLength = ALIGN_NUM;
    }

    // 写入 tiling data
    uint32_t tilingData[2] = {totalLength, tileLength};
    auto rawTilingData = context->GetRawTilingData();
    if (rawTilingData == nullptr) {
        return ge::GRAPH_FAILED;
    }
    rawTilingData->SetDataSize(sizeof(tilingData));
    memcpy(rawTilingData->GetData(), tilingData, sizeof(tilingData));

    // 本算子无需 workspace
    size_t* workspaces = context->GetWorkspaceSizes(1);
    if (workspaces != nullptr) {
        workspaces[0] = 0;
    }

    return ge::GRAPH_SUCCESS;
}

} // namespace optiling

namespace ge {

/**
 * @brief Shape 推导：z 与 x 同形（要求 x、y shape 一致）
 */
static graphStatus AddCustomInferShape(gert::InferShapeContext* context)
{
    const gert::Shape* xShape = context->GetInputShape(0);
    const gert::Shape* yShape = context->GetInputShape(1);
    gert::Shape* zShape = context->GetOutputShape(0);
    if (xShape == nullptr || yShape == nullptr || zShape == nullptr) {
        return ge::GRAPH_FAILED;
    }
    if (xShape->GetDimNum() != yShape->GetDimNum()) {
        return ge::GRAPH_FAILED;
    }
    for (size_t i = 0; i < xShape->GetDimNum(); ++i) {
        if (xShape->GetDim(i) != yShape->GetDim(i)) {
            return ge::GRAPH_FAILED;
        }
    }
    *zShape = *xShape;
    return ge::GRAPH_SUCCESS;
}

/**
 * @brief DataType 推导：z 与 x 同类型（float16）
 */
static graphStatus AddCustomInferDataType(gert::InferDataTypeContext* context)
{
    context->SetOutputDataType(0, context->GetInputDataType(0));
    return ge::GRAPH_SUCCESS;
}

} // namespace ge

namespace ops {

class AddCustomOp : public OpDef {
public:
    explicit AddCustomOp(const char* name) : OpDef(name)
    {
        this->Input("x")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND});
        this->Input("y")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND});
        this->Output("z")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND});

        this->SetInferShape(ge::AddCustomInferShape)
            .SetInferDataType(ge::AddCustomInferDataType);

        this->AICore()
            .SetTiling(optiling::TilingFunc)
            .AddConfig("ascend910")
            .AddConfig("ascend310p")
            .AddConfig("ascend910b");
    }
};

OP_ADD(AddCustomOp);

} // namespace ops
