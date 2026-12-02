/**
 * @file  add_custom.cpp
 * @brief AddCustom 算子 host 侧实现：Tiling、shape/类型推导、算子原型注册
 *
 * 算子定义：
 *   - 名称：AddCustom（核函数名 add_custom）
 *   - 功能：z = x + y（逐元素加法）
 *   - shape：2 维 [N2, N1]；数据类型 float16；数据格式 ND
 */
#include "register/op_def_registry.h"
#include "add_custom_tiling.h"

namespace optiling {

/* 参与计算的 AI Core 个数与每核分块数 */
constexpr uint32_t BLOCK_DIM = 8;
constexpr uint32_t TILE_NUM = 8;

static ge::graphStatus TilingFunc(gert::TilingContext *context)
{
    /* 输入 x、y、z 同 shape（2 维 [N2, N1]，ND），总数据量 = N2 * N1 */
    uint32_t totalLength = context->GetInputShape(0)->GetOriginShape().GetShapeSize();

    AddCustomTilingData tiling;
    tiling.set_totalLength(totalLength);
    tiling.set_tileNum(TILE_NUM);

    context->SetBlockDim(BLOCK_DIM);

    /* 序列化 TilingData 并保存到上下文，kernel 侧通过 GET_TILING_DATA 读取 */
    tiling.SaveToBuffer(context->GetRawTilingData()->GetData(),
                        context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());

    size_t *currentWorkspace = context->GetWorkspaceSizes(1);
    currentWorkspace[0] = 0;

    return ge::GRAPH_SUCCESS;
}
} // namespace optiling

namespace ge {

/* 输出 shape 推导：Add 的输出 shape 等于输入 shape */
static graphStatus InferShape(gert::InferShapeContext *context)
{
    const gert::Shape *inputShape = context->GetInputShape(0);
    gert::Shape *outputShape = context->GetOutputShape(0);
    *outputShape = *inputShape;
    return GRAPH_SUCCESS;
}

/* 输出数据类型推导：float16 */
static graphStatus InferDataType(gert::InferDataTypeContext *context)
{
    context->SetOutputDataType(0, ge::DT_FLOAT16);
    return ge::GRAPH_SUCCESS;
}
} // namespace ge

namespace ops {

class AddCustom : public OpDef {
public:
    explicit AddCustom(const char *name) : OpDef(name)
    {
        /* 输入 x：float16，ND */
        this->Input("x")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND});
        /* 输入 y：float16，ND */
        this->Input("y")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND});
        /* 输出 z：float16，ND */
        this->Output("z")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND});

        this->SetInferShape(ge::InferShape)
            .SetInferDataType(ge::InferDataType);

        this->AICore()
            .SetTiling(optiling::TilingFunc)
            .AddConfig("ascend910b");
    }
};

/* 注册算子到原型库 */
OP_ADD(AddCustom);
} // namespace ops
