/**
 * @file atanh.cpp
 * @brief AtanhCustom 算子 Host 侧实现。
 *
 * 包含三部分内容：
 *   1. TilingFunc：按核数、UB 容量把数据切分好下发给 Kernel；
 *   2. InferShape / InferDataType：图模式下推导输出 shape 与数据类型；
 *   3. OpDef 算子原型定义：声明输入 x，输出 y，并注册到 CANN 框架。
 *
 * 算子规格：单输入 x、单输出 y，shape 为 4 维 [N4, N3, N2, N1]，
 * 数据类型 float16，数据格式 ND。反双曲正切是逐元素运算，与维度的
 * 排列无关，因此 Tiling 与 Kernel 均按展平后的元素总数处理。
 */
#include "atanh_tiling.h"

#include "register/op_def_registry.h"

namespace {
constexpr uint32_t BLOCK_DIM = 8;              // 使用 8 个 AI Core
constexpr uint32_t BUFFER_NUM = 2;             // 与 Kernel 侧保持一致的双缓冲份数
constexpr uint32_t MAX_TILE_ELEMS = 2048;      // 单个 tile 最多 2048 个元素（float16 时 4KB）

inline uint32_t CeilDiv(uint32_t dividend, uint32_t divisor)
{
    if (divisor == 0) {
        return 0;
    }
    return (dividend + divisor - 1) / divisor;
}
} // namespace

namespace optiling {
static ge::graphStatus TilingFunc(gert::TilingContext *context)
{
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const gert::StorageShape *xShape = context->GetInputShape(0);
    if (xShape == nullptr) {
        return ge::GRAPH_FAILED;
    }

    // 逐元素 atanh，输入输出 shape 相同，按展平后的元素总数切分
    const uint32_t totalLength = static_cast<uint32_t>(xShape->GetOriginShape().GetShapeSize());

    // 每个核负责的元素个数：除不尽时向上取整，最后一个核少算一部分
    const uint32_t blockLength = CeilDiv(totalLength, BLOCK_DIM);

    // 每个核再切成 tileNum * BUFFER_NUM 块，保证单块不超过 UB 预算
    uint32_t tileNum = CeilDiv(blockLength, MAX_TILE_ELEMS * BUFFER_NUM);
    if (tileNum == 0) {
        tileNum = 1;
    }

    TilingData tiling;
    tiling.set_totalLength(totalLength);
    tiling.set_tileNum(tileNum);
    context->SetBlockDim(BLOCK_DIM);

    if (context->GetRawTilingData() == nullptr) {
        return ge::GRAPH_FAILED;
    }
    tiling.SaveToBuffer(context->GetRawTilingData()->GetData(), context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());

    // 纯逐元素运算，不需要额外 workspace
    size_t *workspaces = context->GetWorkspaceSizes(1);
    if (workspaces != nullptr) {
        workspaces[0] = 0;
    }
    return ge::GRAPH_SUCCESS;
}
} // namespace optiling

namespace ge {
static graphStatus InferShape(gert::InferShapeContext *context)
{
    const gert::Shape *xShape = context->GetInputShape(0);
    gert::Shape *yShape = context->GetOutputShape(0);
    if (xShape == nullptr || yShape == nullptr) {
        return GRAPH_FAILED;
    }
    // 输出 shape 与输入完全一致：[N4, N3, N2, N1]
    *yShape = *xShape;
    return GRAPH_SUCCESS;
}

static graphStatus InferDataType(gert::InferDataTypeContext *context)
{
    const ge::DataType inputDataType = context->GetInputDataType(0);
    // 输出数据类型跟随输入（float16 -> float16）
    context->SetOutputDataType(0, inputDataType);
    return GRAPH_SUCCESS;
}
} // namespace ge

namespace ops {
class AtanhCustom : public OpDef {
public:
    explicit AtanhCustom(const char *name) : OpDef(name)
    {
        this->Input("x")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND});
        this->Output("y")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND});

        this->SetInferShape(ge::InferShape).SetInferDataType(ge::InferDataType);

        // 关联 Tiling 实现，并声明本算子支持的产品型号
        this->AICore()
            .SetTiling(optiling::TilingFunc)
            .AddConfig("ascend910b")
            .AddConfig("ascend910")
            .AddConfig("ascend310p");
    }
};
OP_ADD(AtanhCustom);
} // namespace ops
