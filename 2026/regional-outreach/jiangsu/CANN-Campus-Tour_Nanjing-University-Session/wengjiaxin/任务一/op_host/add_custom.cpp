/**
 * @file add_custom.cpp
 *
 * add_custom 算子 Host 侧实现（自定义算子工程 op_host 目录）
 * 包含：算子原型注册、Shape 推导、DataType 推导、Tiling 实现
 *
 * 算子定义：z = x + y（逐元素加法）
 *   输入：  x, y  shape [N2, N1]，float16，ND
 *   输出：  z     shape [N2, N1]，float16，ND
 */
#include "add_custom_tiling.h"
#include "register/op_def_registry.h"

namespace optiling {
// 参与并行计算的 AI Core 数（blockDim）
const uint32_t BLOCK_DIM = 8;
// 每个 Core 切分的数据块个数
const uint32_t TILE_NUM = 8;

/**
 * Tiling 实现：计算数据切分参数并写入 Tiling 缓冲区
 *
 * 说明：Kernel 侧按严格 Tiling 处理数据（每核处理 totalLength / blockDim
 * 个元素，再按 tileNum * 2（双缓冲）等分切块），因此 shape 需满足：
 *   totalLength = N2 * N1 能被 BLOCK_DIM(8) * TILE_NUM(8) * BUFFER_NUM(2) = 128
 *   整除，且单块长度 totalLength / 128 为 64 的整数倍
 *   （float16 下满足 128B 对齐的 MTE2 数据搬运要求）。
 *   典型 shape 如 [4, 2048]、[N2, 4096]（N2 为偶数）等满足该约束。
 */
static ge::graphStatus TilingFunc(gert::TilingContext *context)
{
    TilingData tiling;
    // 待处理数据总长度（元素个数）：2D shape [N2, N1] 的总 size
    uint32_t totalLength = context->GetInputShape(0)->GetOriginShape().GetShapeSize();

    context->SetBlockDim(BLOCK_DIM);
    tiling.set_totalLength(totalLength);
    tiling.set_tileNum(TILE_NUM);
    tiling.SaveToBuffer(context->GetRawTilingData()->GetData(), context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());

    // 本算子不需要额外工作空间
    size_t *currentWorkspace = context->GetWorkspaceSizes(1);
    currentWorkspace[0] = 0;
    return ge::GRAPH_SUCCESS;
}
} // namespace optiling

namespace ge {
/**
 * Shape 推导：输出 shape 与输入 shape 相同（[N2, N1]）
 */
static graphStatus InferShape(gert::InferShapeContext *context)
{
    const gert::Shape *x1_shape = context->GetInputShape(0);
    gert::Shape *y_shape = context->GetOutputShape(0);
    *y_shape = *x1_shape;
    return GRAPH_SUCCESS;
}

/**
 * DataType 推导：输出数据类型与输入数据类型相同（float16）
 */
static graphStatus InferDataType(gert::InferDataTypeContext *context)
{
    const auto inputDataType = context->GetInputDataType(0);
    context->SetOutputDataType(0, inputDataType);
    return ge::GRAPH_SUCCESS;
}
} // namespace ge

namespace ops {
/**
 * 算子原型注册：AddCustom
 */
class AddCustom : public OpDef {
public:
    explicit AddCustom(const char *name) : OpDef(name)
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

        this->SetInferShape(ge::InferShape).SetInferDataType(ge::InferDataType);
        this->AICore()
            .SetTiling(optiling::TilingFunc)
            .AddConfig("ascend910")
            .AddConfig("ascend310p")
            .AddConfig("ascend310b")
            .AddConfig("ascend910b");
    }
};
OP_ADD(AddCustom);
} // namespace ops
