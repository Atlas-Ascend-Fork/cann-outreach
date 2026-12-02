/**
 * Host-side implementation for add_custom.
 *
 * add_custom(x, y) = x + y (element-wise)
 * x, y, z: 2-D [N2, N1], float16, ND.
 */

#include <algorithm>
#include <cstdint>
#include <limits>

#include "add_custom_tiling.h"
#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"

namespace optiling {

namespace {
bool CheckInputs(gert::TilingContext *context, uint32_t &totalLength)
{
    if (context == nullptr) {
        return false;
    }

    const auto *xStorage = context->GetInputShape(0);
    const auto *yStorage = context->GetInputShape(1);
    if (xStorage == nullptr || yStorage == nullptr) {
        return false;
    }

    const gert::Shape &xShape = xStorage->GetOriginShape();
    const gert::Shape &yShape = yStorage->GetOriginShape();
    if (xShape.GetDimNum() != 2U || yShape.GetDimNum() != 2U) {
        return false;
    }

    const int64_t rows = xShape.GetDim(0);
    const int64_t cols = xShape.GetDim(1);
    if (rows < 0 || cols < 0) {
        return false;
    }
    if (yShape.GetDim(0) != rows || yShape.GetDim(1) != cols) {
        return false;
    }

    const uint64_t elements =
        static_cast<uint64_t>(rows) * static_cast<uint64_t>(cols);
    if (elements > static_cast<uint64_t>(std::numeric_limits<uint32_t>::max())) {
        return false;
    }
    totalLength = static_cast<uint32_t>(elements);

    const auto *xDesc = context->GetInputDesc(0);
    const auto *yDesc = context->GetInputDesc(1);
    if (xDesc == nullptr || yDesc == nullptr) {
        return false;
    }
    if (xDesc->GetDataType() != ge::DT_FLOAT16 ||
        yDesc->GetDataType() != ge::DT_FLOAT16) {
        return false;
    }

    return true;
}
}  // namespace

static ge::graphStatus TilingFunc(gert::TilingContext *context)
{
    uint32_t totalLength = 0U;
    if (!CheckInputs(context, totalLength)) {
        return ge::GRAPH_FAILED;
    }

    platform_ascendc::PlatformAscendC platform(context->GetPlatformInfo());
    uint32_t coreNum = platform.GetCoreNum();
    if (coreNum == 0U) {
        coreNum = 1U;
    }

    // Every launched core owns at least one element. The kernel splits the
    // flattened range evenly and handles the remainder, so the tiling data only
    // needs the total element count.
    const uint32_t workItems = std::max(totalLength, 1U);
    const uint32_t blockDim = std::max(1U, std::min(coreNum, workItems));
    context->SetBlockDim(blockDim);

    AddCustomTilingData *tiling = context->GetTilingData<AddCustomTilingData>();
    if (tiling == nullptr) {
        return ge::GRAPH_FAILED;
    }
    tiling->totalLength = totalLength;

    // The vector add does not need workspace.
    size_t *workspace = context->GetWorkspaceSizes(1);
    if (workspace != nullptr) {
        workspace[0] = 0U;
    }

    return ge::GRAPH_SUCCESS;
}

}  // namespace optiling

namespace ge {
static graphStatus InferShape(gert::InferShapeContext *context)
{
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const gert::Shape *xShape = context->GetInputShape(0);
    gert::Shape *zShape = context->GetOutputShape(0);
    if (xShape == nullptr || zShape == nullptr) {
        return ge::GRAPH_FAILED;
    }
    *zShape = *xShape;
    return ge::GRAPH_SUCCESS;
}

static graphStatus InferDataType(gert::InferDataTypeContext *context)
{
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const ge::DataType inputType = context->GetInputDataType(0);
    context->SetOutputDataType(0, inputType);
    return ge::GRAPH_SUCCESS;
}
}  // namespace ge

namespace ops {
class AddCustom : public OpDef {
public:
    explicit AddCustom(const char *name) : OpDef(name)
    {
        this->Input("x")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND});
        this->Input("y")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND});
        this->Output("z")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND});

        this->SetInferShape(ge::InferShape).SetInferDataType(ge::InferDataType);
        this->AICore()
            .SetTiling(optiling::TilingFunc)
            .AddConfig("ascend910b");
    }
};

OP_ADD(AddCustom);
}  // namespace ops
