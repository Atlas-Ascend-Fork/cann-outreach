#include "register/op_def_registry.h"
#include "gcd123_tiling.h"

using namespace ge;

namespace optiling {

/**
 * Gcd123 算子 Host 侧实现
 * 输入：self, other（float16，ND，4 维，二者满足 Broadcast 关系）
 * 输出：out（float16，ND，4 维，为 self 与 other broadcast 后的 shape）
 */
static ge::graphStatus Gcd123TilingFunc(gert::TilingContext *context)
{
    Gcd123TilingData tiling;
    const gert::StorageShape *selfShape = context->GetInputShape(0);
    const gert::StorageShape *otherShape = context->GetInputShape(1);
    gert::StorageShape *outShape = context->GetOutputShape(0);

    OP_CHECK_NULL_WITH_LOG(context, selfShape, return ge::GRAPH_FAILED);
    OP_CHECK_NULL_WITH_LOG(context, otherShape, return ge::GRAPH_FAILED);
    OP_CHECK_NULL_WITH_LOG(context, outShape, return ge::GRAPH_FAILED);

    const uint32_t dimNum = 4;
    auto selfDims = selfShape->GetStorageShape();
    auto otherDims = otherShape->GetStorageShape();

    OP_CHECK_IF(selfDims.GetDimNum() != dimNum,
        OP_LOGE(context, "self must be a 4-dim tensor."),
        return ge::GRAPH_FAILED);
    OP_CHECK_IF(otherDims.GetDimNum() != dimNum,
        OP_LOGE(context, "other must be a 4-dim tensor."),
        return ge::GRAPH_FAILED);

    // 校验 Broadcast 关系并计算输出 shape
    uint32_t outDims[dimNum] = {1, 1, 1, 1};
    uint32_t selfS[dimNum] = {1, 1, 1, 1};
    uint32_t otherS[dimNum] = {1, 1, 1, 1};
    for (uint32_t i = 0; i < dimNum; i++) {
        selfS[i] = static_cast<uint32_t>(selfDims.GetDim(i));
        otherS[i] = static_cast<uint32_t>(otherDims.GetDim(i));
        if (selfS[i] != otherS[i] && selfS[i] != 1 && otherS[i] != 1) {
            OP_LOGE(context, "self and other shapes do not satisfy broadcast rules at dim %u.", i);
            return ge::GRAPH_FAILED;
        }
        outDims[i] = selfS[i] > otherS[i] ? selfS[i] : otherS[i];
    }

    // 更新输出 shape
    gert::Shape outStorageShape(outDims);
    outShape->SetStorageShape(outStorageShape);

    // 计算元素总数
    uint32_t selfNum = 1, otherNum = 1, outNum = 1;
    for (uint32_t i = 0; i < dimNum; i++) {
        selfNum *= selfS[i];
        otherNum *= otherS[i];
        outNum *= outDims[i];
    }

    tiling.set_totalNum(outNum);
    tiling.set_selfNum(selfNum);
    tiling.set_otherNum(otherNum);
    tiling.set_dimNum(dimNum);
    for (uint32_t i = 0; i < dimNum; i++) {
        tiling.outShape[i] = outDims[i];
        tiling.selfShape[i] = selfS[i];
        tiling.otherShape[i] = otherS[i];
    }
    tiling.SaveToBuffer(context->GetRawTilingData()->GetData(),
                        context->GetRawTilingData()->GetCapacity());

    context->SetBlockDim(1);
    context->SetTilingKey(0);

    return ge::GRAPH_SUCCESS;
}

}  // namespace optiling

namespace ge {
static ge::graphStatus Gcd123InferShapeFunc(gert::InferShapeContext *context)
{
    const gert::Shape *selfShape = context->GetInputShape(0);
    const gert::Shape *otherShape = context->GetInputShape(1);
    gert::Shape *outShape = context->GetOutputShape(0);

    OP_CHECK_NULL_WITH_LOG(context, selfShape, return ge::GRAPH_FAILED);
    OP_CHECK_NULL_WITH_LOG(context, otherShape, return ge::GRAPH_FAILED);
    OP_CHECK_NULL_WITH_LOG(context, outShape, return ge::GRAPH_FAILED);

    const uint32_t dimNum = 4;
    OP_CHECK_IF(selfShape->GetDimNum() != dimNum,
        OP_LOGE(context, "self must be a 4-dim tensor."),
        return ge::GRAPH_FAILED);
    OP_CHECK_IF(otherShape->GetDimNum() != dimNum,
        OP_LOGE(context, "other must be a 4-dim tensor."),
        return ge::GRAPH_FAILED);

    gert::Shape broadcastShape;
    if (ge::BroadcastShape(*selfShape, *otherShape, broadcastShape) != ge::GRAPH_SUCCESS) {
        OP_LOGE(context, "self and other shapes do not satisfy broadcast rules.");
        return ge::GRAPH_FAILED;
    }
    *outShape = broadcastShape;
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus Gcd123InferDataTypeFunc(gert::InferDataTypeContext *context)
{
    OP_CHECK_NULL_WITH_LOG(context, context->GetInputDataTypePtr(0), return ge::GRAPH_FAILED);
    context->SetOutputDataType(0, context->GetInputDataType(0));
    return ge::GRAPH_SUCCESS;
}
}  // namespace ge

namespace ops {
REGISTER_OP(Gcd123)
    .Input("self")
    .Input("other")
    .Output("out")
    .Aicore()
    .SetTiling(optiling::Gcd123TilingFunc)
    .InferShape(ge::Gcd123InferShapeFunc)
    .InferDataType(ge::Gcd123InferDataTypeFunc);
}  // namespace ops
