/**
 * @file gcd123.cpp
 *
 * Gcd123 算子 host 侧实现：
 *   - OpDef 原型注册（输入 self/other，输出 out；float16 / ND；4 维）
 *   - 输出 Shape 推断（self 与 other 的 4 维 broadcast 结果）
 *   - 输出数据类型推断
 *   - Tiling 实现（下发三个 4 维 Shape 与总元素数，设置分核数）
 *
 * 语义：
 *   out[i] = gcd(round|self[i]|, round|other[i]|)
 * 其中 self / other 为 float16，按 4 维 ND 形状 [N4, N3, N2, N1]
 * 逐元素 broadcast 后计算。
 */
#include <cstdint>

#include "register/op_def_registry.h"

#include "gcd123_tiling.h"

namespace optiling {

// 逻辑分核数（AI Core 数量）。kernel 按 (GetBlockNum, GetBlockIdx)
// 将输出线性区间均匀切分；可按目标平台物理核数（GetCoreNumAiv）调整。
const uint32_t BLOCK_DIM = 16;

static ge::graphStatus TilingFunc(gert::TilingContext *context)
{
    Gcd123TilingData tiling;

    const gert::Shape *selfShape = context->GetInputShape(0);
    const gert::Shape *otherShape = context->GetInputShape(1);
    const gert::Shape *outShape = context->GetOutputShape(0);

    tiling.totalLength = outShape->GetShapeSize();
    context->SetBlockDim(BLOCK_DIM);

    tiling.selfN4 = static_cast<uint32_t>(selfShape->GetDim(0));
    tiling.selfN3 = static_cast<uint32_t>(selfShape->GetDim(1));
    tiling.selfN2 = static_cast<uint32_t>(selfShape->GetDim(2));
    tiling.selfN1 = static_cast<uint32_t>(selfShape->GetDim(3));
    tiling.otherN4 = static_cast<uint32_t>(otherShape->GetDim(0));
    tiling.otherN3 = static_cast<uint32_t>(otherShape->GetDim(1));
    tiling.otherN2 = static_cast<uint32_t>(otherShape->GetDim(2));
    tiling.otherN1 = static_cast<uint32_t>(otherShape->GetDim(3));
    tiling.outN4 = static_cast<uint32_t>(outShape->GetDim(0));
    tiling.outN3 = static_cast<uint32_t>(outShape->GetDim(1));
    tiling.outN2 = static_cast<uint32_t>(outShape->GetDim(2));
    tiling.outN1 = static_cast<uint32_t>(outShape->GetDim(3));

    tiling.SaveToBuffer(context->GetRawTilingData()->GetData(),
                        context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());

    // 本算子不需要 workspace。
    size_t *currentWorkspace = context->GetWorkspaceSizes(1);
    currentWorkspace[0] = 0;
    return ge::GRAPH_SUCCESS;
}

} // namespace optiling

namespace ge {

// 4 维 broadcast：逐维校验 self/other 满足（相等 或 其一为 1），
// 输出形状取较大维；不满足 broadcast 关系时返回 GRAPH_FAILED。
static ge::graphStatus InferShape(gert::InferShapeContext *context)
{
    const gert::Shape *selfShape = context->GetInputShape(0);
    const gert::Shape *otherShape = context->GetInputShape(1);
    gert::Shape *outShape = context->GetOutputShape(0);

    const int32_t numDims = 4;
    int64_t outDims[numDims] = {0, 0, 0, 0};

    for (int32_t d = 0; d < numDims; ++d) {
        const int64_t sd = selfShape->GetDim(d);
        const int64_t od = otherShape->GetDim(d);
        if (sd == od) {
            outDims[d] = sd;
        } else if (sd == 1) {
            outDims[d] = od;
        } else if (od == 1) {
            outDims[d] = sd;
        } else {
            return ge::GRAPH_FAILED;
        }
    }

    for (int32_t d = 0; d < numDims; ++d) {
        outShape->SetDim(d, outDims[d]);
    }
    return ge::GRAPH_SUCCESS;
}

// 输出数据类型与输入一致（float16）。
static ge::graphStatus InferDataType(gert::InferDataTypeContext *context)
{
    const auto inputDataType = context->GetInputDataType(0);
    context->SetOutputDataType(0, inputDataType);
    return ge::GRAPH_SUCCESS;
}

} // namespace ge

namespace ops {

class Gcd123 : public OpDef {
public:
    explicit Gcd123(const char *name) : OpDef(name)
    {
        this->Input("self")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND})
            .AutoContiguous();
        this->Input("other")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND})
            .AutoContiguous();
        this->Output("out")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND})
            .AutoContiguous();

        this->SetInferShape(ge::InferShape).SetInferDataType(ge::InferDataType);

        this->AICore()
            .SetTiling(optiling::TilingFunc)
            .AddConfig("ascend910")
            .AddConfig("ascend910b")
            .AddConfig("ascend310p")
            .AddConfig("ascend310b");
    }
};

OP_ADD(Gcd123);

} // namespace ops
