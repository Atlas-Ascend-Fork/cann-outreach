/**
 * @file relu.cpp
 * @brief Relu 算子 Host 侧实现：算子原型注册、shape/ dtype 推导、Tiling 实现
 *
 * 算子：Relu（y = max(x, 0)）
 * 输入：x，float16，4 维 Shape [N4, N3, N2, N1]，ND 格式
 * 输出：y，float16，同 x，ND 格式
 */
#include "relu_tiling.h"
#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"

namespace optiling {

// 单个分块（单 buffer）最大元素个数，保证 Local Memory（UB）占用可控
constexpr uint32_t MAX_TILE_LENGTH = 4096;

static ge::graphStatus TilingFunc(gert::TilingContext *context)
{
    ReluTilingData tiling;

    // 获取 4 维 Shape [N4, N3, N2, N1] 的原始形状，计算总元素个数
    uint32_t totalLength = context->GetInputShape(0)->GetOriginShape().GetShapeSize();

    // 获取 AI Vector Core 核数，作为并行核数
    auto platformInfo = context->GetPlatformInfo();
    if (platformInfo == nullptr) {
        return ge::GRAPH_FAILED;
    }
    platform_ascendc::PlatformAscendC ascendcPlatform(platformInfo);
    uint32_t coreNum = ascendcPlatform.GetCoreNumAiv();
    context->SetBlockDim(coreNum);

    // Tiling 策略：数据均分到所有 Vector Core，每个核内部再分 tileNum 块做流水
    // kernel 侧 tileLength = (totalLength / coreNum) / tileNum / BUFFER_NUM，
    // 这里取 tileNum 使单个分块数据量不超过 MAX_TILE_LENGTH
    uint32_t blockLength = totalLength / coreNum;
    uint32_t tileNum = (blockLength + 2 * MAX_TILE_LENGTH - 1) / (2 * MAX_TILE_LENGTH);
    if (tileNum == 0) {
        tileNum = 1;
    }

    tiling.set_totalLength(totalLength);
    tiling.set_tileNum(tileNum);
    tiling.SaveToBuffer(context->GetRawTilingData()->GetData(),
                        context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());

    size_t *currentWorkspace = context->GetWorkspaceSizes(1);
    currentWorkspace[0] = 0;

    return ge::GRAPH_SUCCESS;
}
} // namespace optiling

namespace ge {
// 输出 shape 与输入 shape 一致
static ge::graphStatus InferShape(gert::InferShapeContext *context)
{
    const gert::Shape *x_shape = context->GetInputShape(0);
    gert::Shape *y_shape = context->GetOutputShape(0);
    *y_shape = *x_shape;
    return GRAPH_SUCCESS;
}

// 输出 dtype 与输入 dtype 一致（float16）
static ge::graphStatus InferDataType(gert::InferDataTypeContext *context)
{
    const auto inputDataType = context->GetInputDataType(0);
    context->SetOutputDataType(0, inputDataType);
    return ge::GRAPH_SUCCESS;
}
} // namespace ge

namespace ops {
class Relu : public OpDef {
public:
    explicit Relu(const char *name) : OpDef(name)
    {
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

        this->SetInferShape(ge::InferShape).SetInferDataType(ge::InferDataType);

        this->AICore()
            .SetTiling(optiling::TilingFunc);
        this->AICore().AddConfig("ascend910b");
    }
};

OP_ADD(Relu);
} // namespace ops
