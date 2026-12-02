/**
 * @file gcd123.cpp
 * @brief Gcd123 算子 Host 侧实现：算子注册、Shape 推导（broadcast）、Tiling 切分
 */
#include "register/op_def_registry.h"
#include "tiling/platform/platform.h"

#include "gcd123_tiling.h"

#include <cstddef>
#include <cstring>

namespace ops {

namespace {

constexpr size_t GCD123_DIM_NUM = 4;

// 统一按 4 维 [N4, N3, N2, N1] 处理，不足 4 维时在前侧（高位维）补 1
void PadTo4Dims(const gert::Shape &shape, int64_t (&dims)[GCD123_DIM_NUM])
{
    for (size_t i = 0; i < GCD123_DIM_NUM; ++i) {
        dims[i] = 1;
    }
    const size_t dimNum = shape.GetDimNum();
    const size_t offset = GCD123_DIM_NUM - dimNum;
    for (size_t i = 0; i < dimNum; ++i) {
        dims[offset + i] = shape.GetDim(i);
    }
}

} // namespace

/**
 * 输出 Shape 推导：self 与 other 按 broadcast 规则逐维对齐
 */
static ge::graphStatus InferShapeFunc(gert::InferShapeContext *context)
{
    const gert::Shape *selfShape = context->GetInputShape(0);
    const gert::Shape *otherShape = context->GetInputShape(1);
    if (selfShape == nullptr || otherShape == nullptr) {
        return ge::GRAPH_FAILED;
    }
    if (selfShape->GetDimNum() > GCD123_DIM_NUM || otherShape->GetDimNum() > GCD123_DIM_NUM) {
        // 本算子限定输入为 4 维（[N4, N3, N2, N1]）
        return ge::GRAPH_FAILED;
    }

    int64_t selfDims[GCD123_DIM_NUM];
    int64_t otherDims[GCD123_DIM_NUM];
    int64_t outDims[GCD123_DIM_NUM];
    PadTo4Dims(*selfShape, selfDims);
    PadTo4Dims(*otherShape, otherDims);

    for (size_t d = 0; d < GCD123_DIM_NUM; ++d) {
        if (selfDims[d] == otherDims[d]) {
            outDims[d] = selfDims[d];
        } else if (selfDims[d] == 1) {
            outDims[d] = otherDims[d];
        } else if (otherDims[d] == 1) {
            outDims[d] = selfDims[d];
        } else {
            // 两维均大于 1 且不相等，不满足 broadcast 关系
            return ge::GRAPH_FAILED;
        }
    }

    gert::Shape outShape;
    outShape.SetDimNum(GCD123_DIM_NUM);
    for (size_t d = 0; d < GCD123_DIM_NUM; ++d) {
        outShape.SetDim(d, outDims[d]);
    }
    context->SetOutputShape(0, outShape);
    context->SetOutputDataType(0, context->GetInputDataType(0));
    return ge::GRAPH_SUCCESS;
}

/**
 * Tiling：解析 broadcast 后的形状，按 AI Vector Core 数均分输出元素
 */
static ge::graphStatus TilingFunc(gert::TilingContext *context)
{
    const gert::StorageShape *selfShape = context->GetInputShape(0);
    const gert::StorageShape *otherShape = context->GetInputShape(1);
    const gert::StorageShape *outShape = context->GetOutputShape(0);
    if (selfShape == nullptr || otherShape == nullptr || outShape == nullptr) {
        return ge::GRAPH_FAILED;
    }

    Gcd123TilingData tiling;
    (void)memset_s(&tiling, sizeof(tiling), 0, sizeof(tiling));

    tiling.totalNum = 1;
    for (size_t d = 0; d < GCD123_DIM_NUM; ++d) {
        tiling.selfShape[d] = static_cast<uint64_t>(selfShape->GetStorageShape().GetDim(d));
        tiling.otherShape[d] = static_cast<uint64_t>(otherShape->GetStorageShape().GetDim(d));
        tiling.outShape[d] = static_cast<uint64_t>(outShape->GetStorageShape().GetDim(d));
        tiling.totalNum *= tiling.outShape[d];
    }

    // 使用 AI Vector Core 数量均分输出元素
    auto platformInfo = context->GetPlatformInfo();
    uint32_t coreNum = (platformInfo == nullptr) ? 0U : platformInfo->GetCoreNumAiv();
    if (coreNum == 0) {
        coreNum = 8U; // 兜底默认核数
    }
    tiling.blockDims = coreNum;

    context->SetBlockDim(coreNum);
    context->SetTilingKey(0);

    auto rawTilingData = context->GetRawTilingData();
    if (rawTilingData == nullptr) {
        return ge::GRAPH_FAILED;
    }
    errno_t ret = memcpy_s(rawTilingData->GetData(), rawTilingData->GetSize(), &tiling, sizeof(tiling));
    if (ret != EOK) {
        return ge::GRAPH_FAILED;
    }
    rawTilingData->SetDataSize(sizeof(tiling));
    return ge::GRAPH_SUCCESS;
}

/**
 * Gcd123 算子定义：2 输入（self/other）、1 输出（out），float16，ND 格式
 */
class Gcd123Op : public OpDef {
public:
    explicit Gcd123Op(const char *name) : OpDef(name)
    {
        this->Input("self")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("other")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Output("out")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});

        this->SetInferShape(InferShapeFunc);
        this->AICore().SetTiling(TilingFunc);
        this->AICore().AddConfig("ascend910b");
    }
};

OP_ADD(Gcd123Op);

} // namespace ops
