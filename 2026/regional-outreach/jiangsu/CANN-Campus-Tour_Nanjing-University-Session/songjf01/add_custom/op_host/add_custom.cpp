// =============================================================================
// add_custom 算子 Host 侧实现
//
// 算子功能: z = x + y (逐元素加法)
// 输入 x/y: 2D [N2, N1]，float16，ND
// 输出 z:   2D [N2, N1]，float16，ND
//
// 文件内容:
//   1. 算子原型注册 (op 类型 AddCustom)
//   2. Shape / 数据类型推导 (InferShape / InferDataType)
//   3. Host 侧 Tiling 实现 (optiling::TilingFunc)
// =============================================================================
#include "add_custom_tiling.h"
#include "register/op_def_registry.h"

namespace optiling {
// 参与计算的 AICore 数量。逐元素加法无强数据依赖，8 核适用于主流昇腾 AI
// 处理器；若设备 AICore 数量少于该值，请按实际设备调整。
const uint32_t NUM_BLOCKS = 8;

static ge::graphStatus TilingFunc(gert::TilingContext *context)
{
    if (context == nullptr) {
        return ge::GRAPH_FAILED_STATUS;
    }
    const gert::Shape *xShape = context->GetInputShape(0);
    if (xShape == nullptr) {
        return ge::GRAPH_FAILED_STATUS;
    }

    // 逐元素加法: x 与 y 形状相同 (已在 InferShape 中校验)，
    // 总数据量即 x 的元素个数
    const uint64_t totalLength = xShape->GetOriginShape().GetShapeSize();
    if (totalLength == 0) {
        return ge::GRAPH_FAILED_STATUS;
    }

    // 设置 AICore 并发数，Kernel 侧通过 AscendC::GetBlockNum() 获取并按核切分
    context->SetSimdNumBlocks(NUM_BLOCKS);

    AddCustomTilingData *tiling = context->GetTilingData<AddCustomTilingData>();
    tiling->totalLength = totalLength;

    // 本算子不需要 workspace
    size_t *currentWorkspace = context->GetWorkspaceSizes(1);
    currentWorkspace[0] = 0;

    return ge::GRAPH_SUCCESS;
}
}  // namespace optiling

namespace ge {
// 输出 z 与输入 x 同形状；校验输入为 2D 且 x/y 形状一致
static graphStatus InferShape(gert::InferShapeContext *context)
{
    const gert::Shape *xShape = context->GetInputShape(0);
    const gert::Shape *yShape = context->GetInputShape(1);
    gert::Shape *zShape = context->GetOutputShape(0);
    if (xShape == nullptr || yShape == nullptr || zShape == nullptr) {
        return GRAPH_FAILED_STATUS;
    }

    const gert::Shape &xOrigin = xShape->GetOriginShape();
    const gert::Shape &yOrigin = yShape->GetOriginShape();

    // 本算子仅支持 2D 输入
    if (xOrigin.GetDimNum() != 2 || yOrigin.GetDimNum() != 2) {
        return GRAPH_FAILED_STATUS;
    }
    // x 与 y 必须形状一致
    for (uint32_t i = 0; i < xOrigin.GetDimNum(); ++i) {
        if (xOrigin.GetDim(i) != yOrigin.GetDim(i)) {
            return GRAPH_FAILED_STATUS;
        }
    }

    *zShape = *xShape;
    return GRAPH_SUCCESS;
}

// 输出数据类型与输入保持一致
static graphStatus InferDataType(gert::InferDataTypeContext *context)
{
    const auto inputDataType = context->GetInputDataType(0);
    context->SetOutputDataType(0, inputDataType);
    return GRAPH_SUCCESS;
}
}  // namespace ge

namespace ops {
class AddCustom : public OpDef {
public:
    explicit AddCustom(const char *name) : OpDef(name)
    {
        // 输入 x: 2D，float16，ND
        this->Input("x").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        // 输入 y: 2D，float16，ND
        this->Input("y").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        // 输出 z: 2D，float16，ND
        this->Output("z").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});

        this->SetInferShape(ge::InferShape).SetInferDataType(ge::InferDataType);
        this->AICore()
            .SetTiling(optiling::TilingFunc)
            .AddConfig("ascend910b");  // 构建目标须与 CMake 中 ASCEND_SOC_SERIES 一致
    }
};
OP_ADD(AddCustom);
}  // namespace ops
