/**
 * Relu 算子 Host 侧实现
 * 功能：完成 Relu 算子的原型注册、shape 推导与 tiling 切分
 */
#include "register/op_def_registry.h"
#include "relu_tiling.h"

using namespace ge;

namespace ops {

constexpr uint32_t MIN_TILE_LENGTH = 1024;   // 最小切分长度
constexpr uint32_t MAX_TILE_LENGTH = 16384;  // 单次循环最大处理元素数

/**
 * Shape 推导：输出 shape 与输入一致（ND 格式，4 维）
 */
static ge::graphStatus ReluInferShape(gex::InferShapeContext *context)
{
    auto xShape = context->GetInputShape(0);
    auto yShape = context->GetOutputShape(0);
    OPS_CHECK(xShape == nullptr, "ReluInferShape: input shape is null.", return ge::GRAPH_FAILED);
    OPS_CHECK(yShape == nullptr, "ReluInferShape: output shape is null.", return ge::GRAPH_FAILED);

    *yShape = *xShape;
    return ge::GRAPH_SUCCESS;
}

/**
 * 数据类型推导：输出 dtype 与输入一致，均为 float16
 */
static ge::graphStatus ReluInferDataType(gex::InferDataTypeContext *context)
{
    auto xDtype = context->GetInputDataType(0);
    OPS_CHECK(xDtype != ge::DT_FLOAT16,
              "ReluInferDataType: only float16 is supported.",
              return ge::GRAPH_FAILED);
    context->SetOutputDataType(0, xDtype);
    return ge::GRAPH_SUCCESS;
}

/**
 * Tiling：计算总元素数并做切分，下发给 Kernel
 */
static ge::graphStatus ReluTilingFunc(gex::TilingContext *context)
{
    ReluTilingData tiling;
    auto xShape = context->GetInputShape(0);
    OPS_CHECK(xShape == nullptr, "ReluTilingFunc: input shape is null.", return ge::GRAPH_FAILED);

    const gex::Shape &shape = xShape->GetStorageShape();
    uint32_t totalLength = 1;
    for (size_t i = 0; i < shape.GetDimNum(); ++i) {
        totalLength *= static_cast<uint32_t>(shape.GetDim(i));
    }

    uint32_t blockNum = static_cast<uint32_t>(context->GetBlockDim());
    if (blockNum == 0) {
        blockNum = 1;
    }
    // 每个 Core 至少处理 1 个元素
    uint32_t blockLength = totalLength / blockNum;
    if (blockLength == 0) {
        blockLength = totalLength;
        blockNum = 1;
    }

    // 单次循环长度按对齐要求取 min(blockLength, MAX_TILE_LENGTH)
    uint32_t tileLength = blockLength;
    if (tileLength > MAX_TILE_LENGTH) {
        tileLength = MAX_TILE_LENGTH;
    }
    if (tileLength < MIN_TILE_LENGTH) {
        tileLength = blockLength;
    }

    context->SetBlockDim(blockNum);

    tiling.set_totalLength(totalLength);
    tiling.set_blockLength(blockLength);
    tiling.set_tileLength(tileLength);
    tiling.set_tileNum(blockLength / tileLength);

    tiling.SaveToBuffer(context->GetRawTilingData()->GetData(),
                        context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());

    // 本算子无需 workspace
    size_t *workspaces = context->GetWorkspaceSizes(1);
    if (workspaces != nullptr) {
        workspaces[0] = 0;
    }
    return ge::GRAPH_SUCCESS;
}

}  // namespace ops

namespace gex {
REGISTER_OP(Relu)
    .Input("x")
    .Output("y")
    .InputType({{ "x", {ge::DT_FLOAT16} }})
    .OutputType({{ "y", {ge::DT_FLOAT16} }});
}

namespace ops {
IMPL_OP(Relu)
    .InferShape(ReluInferShape)
    .InferDataType(ReluInferDataType)
    .Tiling(ReluTilingFunc);
}
