#include <algorithm>
#include <cstdint>
#include <limits>

#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"
#include "../op_kernel/add_custom_tiling.h"

namespace {

bool SameMatrixShape(const gert::Shape &x, const gert::Shape &y)
{
    return x.GetDimNum() == 2 && y.GetDimNum() == 2 &&
           x.GetDim(0) == y.GetDim(0) && x.GetDim(1) == y.GetDim(1);
}

ge::graphStatus InferShape(gert::InferShapeContext *context)
{
    const auto *x = context->GetInputShape(0);
    const auto *y = context->GetInputShape(1);
    auto *z = context->GetOutputShape(0);
    if (x == nullptr || y == nullptr || z == nullptr || !SameMatrixShape(*x, *y)) {
        return ge::GRAPH_FAILED;
    }
    *z = *x;
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus InferDataType(gert::InferDataTypeContext *context)
{
    if (context->GetInputDataType(0) != ge::DT_FLOAT16 ||
        context->GetInputDataType(1) != ge::DT_FLOAT16) {
        return ge::GRAPH_FAILED;
    }
    context->SetOutputDataType(0, ge::DT_FLOAT16);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus Tile(gert::TilingContext *context)
{
    const auto *x = context->GetInputShape(0);
    const auto *y = context->GetInputShape(1);
    if (x == nullptr || y == nullptr || !SameMatrixShape(x->GetOriginShape(), y->GetOriginShape()) ||
        !SameMatrixShape(x->GetStorageShape(), y->GetStorageShape())) {
        return ge::GRAPH_FAILED;
    }
    const auto &shape = x->GetStorageShape();
    const int64_t rows = shape.GetDim(0);
    const int64_t columns = shape.GetDim(1);
    constexpr int64_t maxElements = std::numeric_limits<uint32_t>::max();
    if (rows < 0 || columns < 0 || (columns != 0 && rows > maxElements / columns)) {
        return ge::GRAPH_FAILED;
    }
    const auto total = static_cast<uint32_t>(rows * columns);
    const uint32_t groups = total / ADD_CUSTOM_GROUP_SIZE + (total % ADD_CUSTOM_GROUP_SIZE != 0);

    auto *platformInfo = context->GetPlatformInfo();
    if (platformInfo == nullptr) {
        return ge::GRAPH_FAILED;
    }
    auto platform = platform_ascendc::PlatformAscendC(platformInfo);
    const uint32_t availableBlocks = platform.GetCoreNumAiv();
    if (availableBlocks == 0) {
        return ge::GRAPH_FAILED;
    }
    const uint32_t blocks = std::max(1U, std::min(groups, availableBlocks));

    auto *tiling = context->GetTilingData<AddCustomTilingData>();
    auto *workspace = context->GetWorkspaceSizes(1);
    if (tiling == nullptr || workspace == nullptr) {
        return ge::GRAPH_FAILED;
    }
    tiling->totalElements = total;
    tiling->blockCount = blocks;
    workspace[0] = 0;
    context->SetBlockDim(blocks);
    return ge::GRAPH_SUCCESS;
}

} // namespace

namespace ops {

class AddCustom : public OpDef {
public:
    explicit AddCustom(const char *name) : OpDef(name)
    {
        this->Input("x").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->Input("y").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->Output("z").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->SetInferShape(InferShape).SetInferDataType(InferDataType);
        this->AICore().SetTiling(Tile).AddConfig("ascend910b");
    }
};

OP_ADD(AddCustom);
} // namespace ops
