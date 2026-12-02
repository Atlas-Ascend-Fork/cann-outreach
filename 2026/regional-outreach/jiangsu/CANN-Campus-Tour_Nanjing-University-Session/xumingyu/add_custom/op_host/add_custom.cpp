/**
 * @file add_custom.cpp
 * @brief add_custom 算子 Host 侧实现：z = x + y（逐元素加法，float16，ND，二维 [N2, N1]）
 *
 * Host 侧负责三件事：
 *   1. InferShape  —— 推导输出张量 z 的 Shape（与输入 x 一致）
 *   2. InferDataType —— 推导输出数据类型（与输入 x 一致，float16）
 *   3. Tiling      —— 按 AI Core 数切分总元素个数，生成下发到 Kernel 的 tiling 数据
 */

#include "add_custom_tiling.h"

#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"

namespace ge {
// ------------------------- 1. Shape 推导 -------------------------
static ge::graphStatus InferShape(gert::InferShapeContext *context)
{
    // 输入 0：x  [N2, N1]
    const gert::Shape *xShape = context->GetInputShape(0);
    if (xShape == nullptr) {
        return ge::GRAPH_FAILED;
    }
    // 输出 0：z 与 x 同 Shape
    gert::Shape *zShape = context->GetOutputShape(0);
    if (zShape == nullptr) {
        return ge::GRAPH_FAILED;
    }
    *zShape = *xShape;
    return ge::GRAPH_SUCCESS;
}

// ------------------------- 2. 数据类型推导 -------------------------
static ge::graphStatus InferDataType(gert::InferDataTypeContext *context)
{
    // z 的数据类型与 x 一致（float16）
    context->SetOutputDataType(0, context->GetInputDataType(0));
    return ge::GRAPH_SUCCESS;
}
}  // namespace ge

namespace optiling {
// 单次搬运元素个数：half 为 2 字节，8192 元素 = 16 KB，便于 UB 双缓冲
constexpr uint32_t TILE_LENGTH = 8192;

// ------------------------- 3. Tiling 计算 -------------------------
static ge::graphStatus TilingFunc(gert::TilingContext *context)
{
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }

    // 输入张量 x 的总元素个数（二维 [N2, N1]）
    const gert::Shape &xShape = context->GetInputShape(0)->GetOriginShape();
    uint32_t totalLength = static_cast<uint32_t>(xShape.GetShapeSize());
    if (totalLength == 0) {
        return ge::GRAPH_FAILED;
    }

    // 按平台信息取 AI Core 数量，用于多核切分
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    uint32_t blockDim = ascendcPlatform.GetCoreNumAiv();
    if (blockDim == 0) {
        blockDim = 1;
    }
    // 元素太少时没必要开满核
    if (totalLength < blockDim) {
        blockDim = 1;
    }

    // 每个核负责的元素个数（向上取整），最后一核用余数兜底
    uint32_t perCoreLength = (totalLength + blockDim - 1) / blockDim;
    // 单核内部分块数
    uint32_t tileNum = (perCoreLength + TILE_LENGTH - 1) / TILE_LENGTH;
    if (tileNum == 0) {
        tileNum = 1;
    }

    context->SetBlockDim(blockDim);

    AddCustomTilingData tiling;
    tiling.set_totalLength(totalLength);
    tiling.set_tileNum(tileNum);

    // 序列化 tiling 数据，Kernel 侧用 GET_TILING_DATA 反序列化
    size_t *currentWorkspace = context->GetWorkspaceSizes(1);
    if (currentWorkspace != nullptr) {
        currentWorkspace[0] = 0;
    }
    tiling.SaveToBuffer(context->GetRawTilingData()->GetData(),
                        context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());

    return ge::GRAPH_SUCCESS;
}
}  // namespace optiling

namespace ops {
// ------------------------- 算子原型注册 -------------------------
class AddCustom : public OpDef {
public:
    explicit AddCustom(const char *name) : OpDef(name)
    {
        this->Input("x")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("y")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Output("z")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});

        this->SetInferShape(ge::InferShape).SetInferDataType(ge::InferDataType);

        // 绑定 Tiling 函数，并声明支持的 AI Core 型号（如为 910B 环境）
        this->AICore().SetTiling(optiling::TilingFunc);
        this->AICore().AddConfig("ascend910b");
        this->AICore().AddConfig("ascend910");
    }
};

OP_ADD(AddCustom);
}  // namespace ops
