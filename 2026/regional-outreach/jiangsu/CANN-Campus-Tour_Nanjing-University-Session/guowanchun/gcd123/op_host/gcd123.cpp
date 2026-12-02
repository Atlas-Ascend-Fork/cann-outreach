/**
 * @file gcd123.cpp
 * @brief Gcd123 算子 Host 侧实现：算子注册、Shape 推导（Broadcast）、数据类型推导与 Tiling 切分
 */
#include "gcd123_tiling.h"
#include "register/op_def_registry.h"

using namespace ge;

namespace ops {

/**
 * 计算两个 4 维 shape 之间的 Broadcast 结果
 * 仅当每一维相等或其中一维为 1 时满足 Broadcast 关系
 */
static graphStatus BroadcastShape(const gert::Shape &a, const gert::Shape &b, gert::Shape &out)
{
    for (uint32_t i = 0; i < GCD123_DIM_NUM; ++i) {
        uint32_t dimA = static_cast<uint32_t>(a.GetDim(i));
        uint32_t dimB = static_cast<uint32_t>(b.GetDim(i));
        if (dimA != dimB && dimA != 1 && dimB != 1) {
            return GRAPH_FAILED; // self 与 other 不满足 Broadcast 关系
        }
        out.SetDim(i, dimA == 1 ? dimB : dimA);
    }
    return GRAPH_SUCCESS;
}

// 输出 shape = self 与 other Broadcast 后的 shape
static graphStatus InferShapeFunc(gert::InferShapeContext *context)
{
    const gert::Shape *selfShape = context->GetInputShape(0);
    const gert::Shape *otherShape = context->GetInputShape(1);
    gert::Shape *outShape = context->GetOutputShape(0);
    if (selfShape == nullptr || otherShape == nullptr || outShape == nullptr) {
        return GRAPH_FAILED;
    }
    if (selfShape->GetDimNum() != GCD123_DIM_NUM || otherShape->GetDimNum() != GCD123_DIM_NUM) {
        return GRAPH_FAILED; // 本算子仅支持 4 维输入
    }
    return BroadcastShape(*selfShape, *otherShape, *outShape);
}

// 输入输出数据类型均为 float16
static graphStatus InferDataTypeFunc(gert::InferDataTypeContext *context)
{
    context->SetOutputDataType(0, ge::DT_FLOAT16);
    return GRAPH_SUCCESS;
}

/**
 * Tiling：填充输入输出 shape、Broadcast 步长与多核切分信息
 * 步长以元素个数为单位；shape 中为 1 的维（广播维）步长置 0
 */
static graphStatus TilingFunc(gert::TilingContext *context)
{
    const gert::Shape *selfShape = context->GetInputShape(0);
    const gert::Shape *otherShape = context->GetInputShape(1);
    gert::Shape outShape;
    if (selfShape == nullptr || otherShape == nullptr ||
        BroadcastShape(*selfShape, *otherShape, outShape) != GRAPH_SUCCESS) {
        return GRAPH_FAILED;
    }

    Gcd123TilingData tiling;
    uint32_t totalNum = 1;
    uint32_t selfStrides[GCD123_DIM_NUM] = {1, 1, 1, 1};
    uint32_t otherStrides[GCD123_DIM_NUM] = {1, 1, 1, 1};

    // 自内向外计算步长（元素个数），广播维（dim==1）步长为 0
    for (int32_t d = GCD123_DIM_NUM - 2; d >= 0; --d) {
        uint32_t selfDim = static_cast<uint32_t>(selfShape->GetDim(d + 1));
        uint32_t otherDim = static_cast<uint32_t>(otherShape->GetDim(d + 1));
        selfStrides[d] = selfDim == 1 ? 0 : selfStrides[d + 1] * selfDim;
        otherStrides[d] = otherDim == 1 ? 0 : otherStrides[d + 1] * otherDim;
    }
    for (uint32_t d = 0; d < GCD123_DIM_NUM; ++d) {
        uint32_t selfDim = static_cast<uint32_t>(selfShape->GetDim(d));
        uint32_t otherDim = static_cast<uint32_t>(otherShape->GetDim(d));
        uint32_t outDim = static_cast<uint32_t>(outShape.GetDim(d));
        if (selfDim == 1) {
            selfStrides[d] = 0;
        }
        if (otherDim == 1) {
            otherStrides[d] = 0;
        }
        tiling.set_selfDims(d, selfDim);
        tiling.set_otherDims(d, otherDim);
        tiling.set_selfStrides(d, selfStrides[d]);
        tiling.set_otherStrides(d, otherStrides[d]);
        totalNum *= outDim;
    }

    // 固定使用 8 个 AI Core 进行切分
    constexpr uint32_t kBlockDim = 8;
    tiling.set_totalNum(totalNum);
    tiling.set_blockDim(kBlockDim);
    if (tiling.SaveToBuffer(context->GetRawTilingData()->GetData(),
                            context->GetRawTilingData()->GetCapacity()) == false) {
        return GRAPH_FAILED;
    }
    context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());
    context->SetBlockDim(kBlockDim);
    return GRAPH_SUCCESS;
}

// 算子注册：2 个输入 self / other，1 个输出 out，float16，ND
class Gcd123Op : public OpDef {
public:
    Gcd123Op()
    {
        this->Op<Gcd123Op>()
            .Input("self")
                .ParamType(REQUIRED)
                .DataType({ge::DT_FLOAT16})
                .Format({ge::FORMAT_ND})
            .Input("other")
                .ParamType(REQUIRED)
                .DataType({ge::DT_FLOAT16})
                .Format({ge::FORMAT_ND})
            .Output("out")
                .ParamType(REQUIRED)
                .DataType({ge::DT_FLOAT16})
                .Format({ge::FORMAT_ND})
            .InferShape(InferShapeFunc)
            .InferDataType(InferDataTypeFunc)
            .Tiling(TilingFunc);
    }
};

REGISTER_OP(Gcd123Op);
} // namespace ops
