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
    uint64_t ubSize = 0;
    int64_t coreNum = 0;
    if (GetPlatformInfo(context, ubSize, coreNum) != ge::GRAPH_SUCCESS ||
        GetWorkspaceSize(context) != ge::GRAPH_SUCCESS) return ge::GRAPH_FAILED;
    auto* tiling = context->GetTilingData<AddcmulTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);
    auto* desc = context->GetInputDesc(0);
    auto* shape = context->GetInputShape(0);
    auto* attrs = context->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context, desc);
    OP_CHECK_NULL_WITH_CONTEXT(context, shape);
    OP_CHECK_NULL_WITH_CONTEXT(context, attrs);
    const auto dtype = desc->GetDataType();
    OP_CHECK_IF(dtype != ge::DT_FLOAT && dtype != ge::DT_FLOAT16,
        OP_LOGE(context, "Only float32 and float16 are supported"), return ge::GRAPH_FAILED);
    for (size_t i = 1; i < 3; ++i) {
        const auto* otherDesc = context->GetInputDesc(i);
        const auto* otherShape = context->GetInputShape(i);
        OP_CHECK_NULL_WITH_CONTEXT(context, otherDesc);
        OP_CHECK_NULL_WITH_CONTEXT(context, otherShape);
        OP_CHECK_IF(otherDesc->GetDataType() != dtype || otherShape->GetStorageShape() != shape->GetStorageShape(),
            OP_LOGE(context, "All three inputs must have identical dtype and shape"), return ge::GRAPH_FAILED);
    }
    const float* value = attrs->GetAttrPointer<float>(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, value);
    const int64_t total = shape->GetStorageShape().GetShapeSize();
    OP_CHECK_IF(total < 0, OP_LOGE(context, "Invalid dynamic shape"), return ge::GRAPH_FAILED);
    const int64_t typeSize = dtype == ge::DT_FLOAT16 ? 2 : 4;
    const int64_t alignment = 32 / typeSize;
    const int64_t block = total > 0 ? CeilAlign(CeilDiv(total, coreNum), alignment) : alignment;
    const int64_t cores = total > 0 ? CeilDiv(total, block) : 1;
    // Four double-buffered T queues, plus four float computation buffers.
    OP_CHECK_IF(ubSize <= 4096, OP_LOGE(context, "Insufficient UB"), return ge::GRAPH_FAILED);
    int64_t tile = FloorAlign(static_cast<int64_t>(ubSize - 4096) / (8 * typeSize + 16), alignment);
    if (tile > 4096) tile = 4096;
    if (tile > block) tile = block;
    OP_CHECK_IF(tile < alignment, OP_LOGE(context, "Insufficient UB tile capacity"), return ge::GRAPH_FAILED);
    tiling->totalNum = total;
    tiling->blockFactor = block;
    tiling->ubFactor = tile;
    tiling->value = *value;
    context->SetBlockDim(cores);
    context->SetTilingKey(dtype == ge::DT_FLOAT16 ? GET_TPL_TILING_KEY(ADDCMUL_TPL_SCH_MODE_0) : GET_TPL_TILING_KEY(ADDCMUL_TPL_SCH_MODE_1));
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForAddcmul([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

struct AddcmulCompileInfo {};

IMPL_OP_OPTILING(Addcmul).Tiling(AddcmulTilingFunc).TilingParse<AddcmulCompileInfo>(TilingParseForAddcmul);

} // namespace optiling
