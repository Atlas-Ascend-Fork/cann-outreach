#include "../op_kernel/gcd123_tiling.h"

#include <algorithm>

#include "register/op_def_registry.h"

namespace optiling {

// 每个输出维度在扁平索引中的除数，用于 Kernel 侧坐标还原（此处仅校验用）
static uint32_t ShapeTotal(const gert::Shape &shape)
{
    uint32_t total = 1;
    for (int64_t i = 0; i < shape.GetDimNum(); ++i) {
        total *= static_cast<uint32_t>(shape.GetDim(i));
    }
    return total;
}

static ge::graphStatus TilingFunc(gert::TilingContext *context)
{
    const gert::Shape *selfShape = context->GetInputShape(0);
    const gert::Shape *otherShape = context->GetInputShape(1);
    if (selfShape == nullptr || otherShape == nullptr) {
        return ge::GRAPH_FAILED;
    }

    // 本算子限定输入为 4 维 [N4, N3, N2, N1]
    if (selfShape->GetDimNum() != 4 || otherShape->GetDimNum() != 4) {
        return ge::GRAPH_FAILED;
    }

    Gcd123TilingData *tiling = context->GetTilingData<Gcd123TilingData>();

    uint32_t dimSize[4] = {1, 1, 1, 1};
    uint32_t selfStride[4] = {0, 0, 0, 0};
    uint32_t otherStride[4] = {0, 0, 0, 0};
    uint32_t outTotal = 1;

    // 逐维校验 Broadcast 关系，并计算输出维度大小与两路输入步长（单位：元素数）
    for (int64_t d = 0; d < 4; ++d) {
        uint32_t a = static_cast<uint32_t>(selfShape->GetDim(d));
        uint32_t b = static_cast<uint32_t>(otherShape->GetDim(d));
        if (a != b && a != 1 && b != 1) {
            return ge::GRAPH_FAILED; // 不满足 Broadcast 关系
        }
        uint32_t dim = std::max(a, b);

        // 该维输出坐标跨 dim 个元素后回到本维起点
        selfStride[d] = (a == 1 && dim > 1) ? 0 : 1;
        otherStride[d] = (b == 1 && dim > 1) ? 0 : 1;

        // 步长需要乘以后面各维大小，此处先记录本维大小，循环结束后统一换算
        dimSize[d] = dim;
        outTotal *= dim;
    }

    // 将“本维为 1”的步长换算为 0（Broadcast 复用），其余维换算为元素步长
    uint32_t selfStrideN4 = selfStride[0] * dimSize[1] * dimSize[2] * dimSize[3];
    uint32_t selfStrideN3 = selfStride[1] * dimSize[2] * dimSize[3];
    uint32_t selfStrideN2 = selfStride[2] * dimSize[3];
    uint32_t selfStrideN1 = selfStride[3];
    uint32_t otherStrideN4 = otherStride[0] * dimSize[1] * dimSize[2] * dimSize[3];
    uint32_t otherStrideN3 = otherStride[1] * dimSize[2] * dimSize[3];
    uint32_t otherStrideN2 = otherStride[2] * dimSize[3];
    uint32_t otherStrideN1 = otherStride[3];

    tiling->outTotal = outTotal;
    tiling->dimN4 = dimSize[0];
    tiling->dimN3 = dimSize[1];
    tiling->dimN2 = dimSize[2];
    tiling->dimN1 = dimSize[3];
    tiling->selfStrideN4 = selfStrideN4;
    tiling->selfStrideN3 = selfStrideN3;
    tiling->selfStrideN2 = selfStrideN2;
    tiling->selfStrideN1 = selfStrideN1;
    tiling->otherStrideN4 = otherStrideN4;
    tiling->otherStrideN3 = otherStrideN3;
    tiling->otherStrideN2 = otherStrideN2;
    tiling->otherStrideN1 = otherStrideN1;

    // 空输出至少使用 1 个核；有数据时最多使用 8 个核
    context->SetBlockDim(std::min(outTotal, static_cast<uint32_t>(8)));

    size_t *currentWorkspace = context->GetWorkspaceSizes(1);
    if (currentWorkspace != nullptr) {
        currentWorkspace[0] = 0;
    }
    return ge::GRAPH_SUCCESS;
}
} // namespace optiling

namespace ge {
static graphStatus InferShape(gert::InferShapeContext *context)
{
    const gert::Shape *selfShape = context->GetInputShape(0);
    const gert::Shape *otherShape = context->GetInputShape(1);
    gert::Shape *outShape = context->GetOutputShape(0);
    if (selfShape == nullptr || otherShape == nullptr || outShape == nullptr) {
        return GRAPH_FAILED;
    }
    if (selfShape->GetDimNum() != 4 || otherShape->GetDimNum() != 4) {
        return GRAPH_FAILED;
    }

    outShape->SetDimNum(4);
    for (int64_t d = 0; d < 4; ++d) {
        int64_t a = selfShape->GetDim(d);
        int64_t b = otherShape->GetDim(d);
        if (a != b && a != 1 && b != 1) {
            return GRAPH_FAILED; // 不满足 Broadcast 关系
        }
        outShape->SetDim(d, std::max(a, b));
    }
    return GRAPH_SUCCESS;
}

static graphStatus InferDataType(gert::InferDataTypeContext *context)
{
    context->SetOutputDataType(0, context->GetInputDataType(0));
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
            .Format({ge::FORMAT_ND});
        this->Input("other")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND});
        this->Output("out")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND});

        this->SetInferShape(ge::InferShape)
            .SetInferDataType(ge::InferDataType);
        this->AICore()
            .SetTiling(optiling::TilingFunc)
            .AddConfig("ascend910b"); // 请按实际处理器型号修改，如 ascend910_93
    }
};
OP_ADD(Gcd123);
} // namespace ops
