/**
 * @file    add_custom.cpp
 * @brief   AddCustom 算子 Host 侧实现
 *
 * 算子定义：
 *   - 名称：AddCustom（kernel 入口 add_custom）
 *   - 功能：z = x + y（逐元素加法）
 *   - Shape：2 维 [N2, N1]
 *   - 数据类型：float16
 *   - 数据格式：ND
 *
 * 本文件包含：
 *   1. optiling::TilingFunc   - Tiling 计算（参与计算的核数、每核分块数、总数据量）
 *   2. ge::InferShape         - Shape 推导（输出 shape = 输入 shape，并校验 2D 同 shape）
 *   3. ge::InferDataType      - 数据类型推导（输出 dtype = 输入 dtype）
 *   4. ops::AddCustom         - 算子原型注册（fp16 / ND）
 */

#include "register/op_def_registry.h"
#include "add_custom_tiling.h"

namespace optiling {
// 参与计算的 AI Core 个数（不得大于芯片 AI Core 总数，示例取 8，可按芯片调整）
constexpr uint32_t BLOCK_DIM = 8;
// UB 总预算（字节）：以 910B 的 256KB UB 为例，预留 192KB 给三组输入/输出队列
constexpr uint32_t UB_BUDGET = 196608;
// 双缓冲流水，必须与 kernel 侧 BUFFER_NUM 保持一致
constexpr uint32_t BUFFER_NUM = 2;

static ge::graphStatus TilingFunc(gert::TilingContext *context)
{
    TilingData tiling;
    // 总元素个数：2D [N2, N1] 张量在 ND 格式下内存连续，等于 N2 * N1
    const uint32_t totalLength =
        static_cast<uint32_t>(context->GetInputShape(0)->GetOriginShape().GetShapeSize());
    context->SetBlockDim(BLOCK_DIM);

    // 每核分块数：按 UB 预算推导，保证队列缓冲不越界
    // 每个 tile 需要 x / y / z 三组队列，各占 BUFFER_NUM * tileLen * sizeof(fp16)
    const uint32_t blockLength = (totalLength + BLOCK_DIM - 1) / BLOCK_DIM;
    const uint32_t maxTileLen = UB_BUDGET / (3 * BUFFER_NUM * sizeof(uint16_t));
    uint32_t tileNum = (blockLength + maxTileLen - 1) / maxTileLen;
    if (tileNum == 0) {
        tileNum = 1;
    }

    tiling.set_totalLength(totalLength);
    tiling.set_tileNum(tileNum);
    tiling.SaveToBuffer(context->GetRawTilingData()->GetData(), context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());
    context->SetTilingKey(1);

    size_t *currentWorkspace = context->GetWorkspaceSizes(1);
    currentWorkspace[0] = 0;
    return ge::GRAPH_SUCCESS;
}
} // namespace optiling

namespace ge {
// 输出 shape = 输入 shape；校验两个输入均为 2D 且同 shape
static ge::graphStatus InferShape(gert::InferShapeContext *context)
{
    const gert::Shape *in0 = context->GetInputShape(0);
    const gert::Shape *in1 = context->GetInputShape(1);
    if (in0->GetOriginShape().GetDimNum() != 2 || in1->GetOriginShape().GetDimNum() != 2 ||
        in0->GetOriginShape().GetShapeSize() != in1->GetOriginShape().GetShapeSize()) {
        return ge::GRAPH_FAILED;
    }
    gert::Shape *outputShape = context->GetOutputShape(0);
    *outputShape = *in0;
    return ge::GRAPH_SUCCESS;
}

// 输出数据类型 = 输入数据类型
static ge::graphStatus InferDataType(gert::InferDataTypeContext *context)
{
    context->SetOutputDataType(0, context->GetInputDataType(0));
    return ge::GRAPH_SUCCESS;
}
} // namespace ge

namespace ops {
class AddCustom : public OpDef {
public:
    explicit AddCustom(const char *name) : OpDef(name)
    {
        // 输入 x
        this->Input("x")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        // 输入 y
        this->Input("y")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        // 输出 z
        this->Output("z")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});

        this->SetInferShape(ge::InferShape)
            .SetInferDataType(ge::InferDataType);
        this->AICore()
            .SetTiling(optiling::TilingFunc)
            .AddConfig("ascend910b"); // 按实际芯片修改，如 ascend910 / ascend310
    }
};

OP_ADD(AddCustom);
} // namespace ops
