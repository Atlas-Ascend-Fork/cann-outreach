/*!
 * \file addcmul_tiling.cpp
 * \brief Addcmul 算子 Tiling 实现
 */

#include "register/op_def_registry.h"
#include "op_common/log/log.h"
#include "op_common/op_host/util/math_util.h"
#include "op_common/op_host/util/platform_util.h"
#include "../op_kernel/addcmul_tiling_data.h"
#include "../op_kernel/addcmul_tiling_key.h"

namespace optiling {

using Ops::Base::CeilDiv;
using Ops::Base::CeilAlign;
using Ops::Base::FloorDiv;
using Ops::Base::FloorAlign;
using Ops::Base::GetUbBlockSize;

constexpr uint32_t WS_SYS_SIZE = 0U;
constexpr int64_t TYPE_SIZE = 4;
constexpr int64_t MIN_SPLIT_THRESHOLD = 1024;

static const gert::Shape g_vec_1_shape = {1};

static inline const gert::Shape EnsureNotScalar(const gert::Shape& in_shape) {
    if (in_shape.GetDimNum() == 0) {
        return g_vec_1_shape;
    }
    return in_shape;
}

static ge::graphStatus GetPlatformInfo(gert::TilingContext* context, uint64_t& ubSize, int64_t& coreNum)
{
    fe::PlatFormInfos* platformInfoPtr = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfoPtr);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfoPtr);
    coreNum = ascendcPlatform.GetCoreNumAiv();
    OP_CHECK_IF(coreNum == 0, OP_LOGE(context, "coreNum is 0"), return ge::GRAPH_FAILED);
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    OP_CHECK_IF(ubSize == 0, OP_LOGE(context, "ubSize is 0"), return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus GetWorkspaceSize(gert::TilingContext* context)
{
    size_t* currentWorkspace = context->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, currentWorkspace);
    currentWorkspace[0] = WS_SYS_SIZE;
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus AddcmulTilingFunc(gert::TilingContext* context)
{
    // Equal-shaped ND inputs; only positive, 256-element-aligned totals are supported.
    uint64_t ubSize;
    int64_t coreNum;
    OP_CHECK_IF(
        GetPlatformInfo(context, ubSize, coreNum) != ge::GRAPH_SUCCESS,
        OP_LOGE(context, "GetPlatformInfo error"),
        return ge::GRAPH_FAILED);

    OP_CHECK_IF(
        GetWorkspaceSize(context) != ge::GRAPH_SUCCESS,
        OP_LOGE(context, "GetWorkspaceSize error"),
        return ge::GRAPH_FAILED);

    AddcmulTilingData* tiling = context->GetTilingData<AddcmulTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);

    auto desc = context->GetInputDesc(0);
    if (desc == nullptr) return ge::GRAPH_FAILED;
    auto dtype = desc->GetDataType();
    if (dtype != ge::DT_FLOAT && dtype != ge::DT_FLOAT16) return ge::GRAPH_FAILED;
    auto firstShape = context->GetInputShape(0);
    if (firstShape == nullptr) return ge::GRAPH_FAILED;
    const auto& baseShape = firstShape->GetStorageShape();
    const int64_t count = baseShape.GetShapeSize();
    if (count <= 0 || count % 256 != 0) return ge::GRAPH_FAILED;
    for (int i = 0; i < 3; ++i) {
        auto shape = context->GetInputShape(i);
        auto inputDesc = context->GetInputDesc(i);
        if (shape == nullptr || inputDesc == nullptr || inputDesc->GetDataType() != dtype ||
            inputDesc->GetStorageFormat() != ge::FORMAT_ND) return ge::GRAPH_FAILED;
        const auto& dims = shape->GetStorageShape();
        if (dims.GetDimNum() != baseShape.GetDimNum()) return ge::GRAPH_FAILED;
        for (size_t d = 0; d < dims.GetDimNum(); ++d)
            if (dims.GetDim(d) != baseShape.GetDim(d)) return ge::GRAPH_FAILED;
    }
    auto attrs = context->GetAttrs();
    if (attrs == nullptr) return ge::GRAPH_FAILED;
    auto value = attrs->GetAttrPointer<float>(0);
    if (value == nullptr || ubSize < 16384) return ge::GRAPH_FAILED;
    int64_t blocks = coreNum < 8 ? coreNum : 8;
    // count is already a positive multiple of 256. A divisor always exists (blocks=1).
    // Thus blockFactor is a positive multiple of ubFactor, and
    // blockFactor * blocks == totalNum: no partial tile or unassigned tail exists.
    while (blocks > 1 && count % (blocks * 256) != 0) --blocks;
    tiling->totalNum = count;
    tiling->blockFactor = count / blocks;
    tiling->ubFactor = 256;
    tiling->value = *value;
    tiling->reserved = 0;
    context->SetBlockDim(blocks);
    uint64_t tilingKey = dtype == ge::DT_FLOAT16
        ? GET_TPL_TILING_KEY(ADDCMUL_TPL_SCH_MODE_0)
        : GET_TPL_TILING_KEY(ADDCMUL_TPL_SCH_MODE_1);
    context->SetTilingKey(tilingKey);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForAddcmul([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

struct AddcmulCompileInfo {};

IMPL_OP_OPTILING(Addcmul).Tiling(AddcmulTilingFunc).TilingParse<AddcmulCompileInfo>(TilingParseForAddcmul);

} // namespace optiling
