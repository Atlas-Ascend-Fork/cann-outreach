/**
 * Copyright (c) 2024 Huawei Technologies Co., Ltd.
 *
 * add_custom 算子 Host 侧实现 —— CANN 8.x
 *
 * 包含三部分:
 *   1) 算子原型注册(入口): 声明输入 / 输出及其 dtype / format, 关联 InferShape 与 Tiling
 *   2) shape 推导: 输出 z 的 shape = 输入 x 的 shape
 *   3) Tiling 实现: 计算 totalLength / tileNum, 序列化保存到 tiling buffer
 *
 * 算子: z = x + y, x / y / z 均为 float16, ND, shape [N2, N1]
 */

#include "register/op_def_registry.h"
#include "register/tilingdata_base.h"
#include "add_custom_tiling.h"

// ---------------------------------------------------------------------------
// 3) Tiling 实现
// ---------------------------------------------------------------------------
namespace optiling {
constexpr uint32_t BLOCK_DIM = 8;  // 使用的 AI Core 数(核间并行度)
constexpr uint32_t TILE_NUM = 8;   // 每个核上的数据分块数(核内并行度)

// Tiling 函数: 获取输入 shape -> 计算 tiling 参数 -> 序列化保存 -> 设置 BlockDim / TilingKey
static ge::graphStatus TilingFunc(gert::TilingContext *context)
{
    AddCustomTilingData tiling;
    // 输入 x 的总元素个数(2 维 [N2, N1] -> N2 * N1)
    uint32_t totalLength = context->GetInputTensor(0)->GetShapeSize();

    tiling.set_totalLength(totalLength);
    tiling.set_tileNum(TILE_NUM);

    // 序列化 tiling 数据到 tiling buffer
    tiling.SaveToBuffer(context->GetRawTilingData()->GetData(),
                        context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());

    // 设置执行核数与 TilingKey
    context->SetBlockDim(BLOCK_DIM);
    context->SetTilingKey(1);

    // 本算子不使用额外 workspace, 大小为 0
    size_t *currentWorkspace = context->GetWorkspaceSizes(1);
    currentWorkspace[0] = 0;

    return ge::GRAPH_SUCCESS;
}
}  // namespace optiling

// ---------------------------------------------------------------------------
// 2) shape 推导: 输出 z 的 shape 等于输入 x 的 shape
// ---------------------------------------------------------------------------
namespace {
ge::graphStatus InferShape(ge::InferContext *context)
{
    ge::Shape xShape = context->GetInputShape(0);
    context->SetOutputShape(0, xShape);
    return ge::GRAPH_SUCCESS;
}
}  // namespace

// ---------------------------------------------------------------------------
// 1) 算子原型注册(入口函数)
// ---------------------------------------------------------------------------
namespace ops {
class AddCustom : public OpDef {
public:
    explicit AddCustom(const char *name) : OpDef(name)
    {
        // 输入 x: 必选, float16, ND
        this->Input("x")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND});

        // 输入 y: 必选, float16, ND
        this->Input("y")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND});

        // 输出 z: 必选, float16, ND
        this->Output("z")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND});

        // 关联 shape 推导函数
        this->SetInferShape(InferShape);

        // 关联 Tiling 函数
        this->AICore().SetTiling(optiling::TilingFunc);

        // 注册算子支持的 AI 处理器型号(请替换为实际型号, 如 ascend910b / ascend910 / ascend310p3)
        this->AICore().AddConfig("ascend910b");
    }
};
OP_ADD(AddCustom);
}  // namespace ops
