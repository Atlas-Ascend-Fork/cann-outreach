#include "add_custom_tiling.h"
#include "register/op_def_registry.h"

namespace optiling {

static ge::graphStatus TilingFunc(gert::TilingContext* context)
{
    const gert::StorageShape* xShape = context->GetInputShape(0);
    const gert::StorageShape* yShape = context->GetInputShape(1);
    const gert::StorageShape* zShape = context->GetOutputShape(0);

    GE_CHECK_NOTNULL(xShape);
    GE_CHECK_NOTNULL(yShape);
    GE_CHECK_NOTNULL(zShape);

    const int64_t* xDim = xShape->GetStorageShape().GetDimPtr();
    const int64_t* yDim = yShape->GetStorageShape().GetDimPtr();
    const int64_t* zDim = zShape->GetStorageShape().GetDimPtr();

    if (xShape->GetStorageShape().GetDimNum() != 2 ||
        yShape->GetStorageShape().GetDimNum() != 2 ||
        zShape->GetStorageShape().GetDimNum() != 2) {
        GE_LOG(ERROR, "AddCustom requires 2D tensor input/output.");
        return ge::GRAPH_FAILED;
    }

    if (xDim[0] != yDim[0] || xDim[1] != yDim[1] ||
        xDim[0] != zDim[0] || xDim[1] != zDim[1]) {
        GE_LOG(ERROR, "AddCustom requires identical input/output shapes.");
        return ge::GRAPH_FAILED;
    }

    AddCustomTilingData tiling;
    uint64_t totalElementNum = static_cast<uint64_t>(xDim[0]) * static_cast<uint64_t>(xDim[1]);
    if (totalElementNum == 0) {
        context->SetTilingKey(0);
        return ge::GRAPH_SUCCESS;
    }

    constexpr uint32_t calcLength = 32 * 1024 / sizeof(half);
    uint32_t repeatTimes = static_cast<uint32_t>((totalElementNum + calcLength - 1) / calcLength);

    tiling.totalElementNum = totalElementNum;
    tiling.repeatTimes = repeatTimes;
    tiling.calcLength = calcLength;

    context->SetTilingKey(1);
    context->SetBlockDim(repeatTimes);
    context->SetTilingData(&tiling, sizeof(tiling));

    return ge::GRAPH_SUCCESS;
}

} // namespace optiling

namespace ge {

REG_OP(AddCustom)
    .INPUT(x, TensorType({DT_FLOAT16}))
    .INPUT(y, TensorType({DT_FLOAT16}))
    .OUTPUT(z, TensorType({DT_FLOAT16}))
    .REQUIRED_UNIQUE()
    .OP_END_DEF();

REG_OP_BUILD_FUNC(add_custom, optiling::TilingFunc);

} // namespace ge