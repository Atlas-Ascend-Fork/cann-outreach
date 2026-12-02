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
constexpr int64_t ALIGN_BYTES = 32;
constexpr int64_t MAX_UB_TILE_ELEMS = 4096;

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

    const gert::StorageShape* inputShape = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputShape);
    int64_t totalNum = inputShape->GetStorageShape().GetShapeSize();
    OP_CHECK_IF(totalNum < 0, OP_LOGE(context, "invalid totalNum"), return ge::GRAPH_FAILED);

    auto inputDesc = context->GetInputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputDesc);
    bool isHalf = (inputDesc->GetDataType() == ge::DT_FLOAT16);
    int64_t typeSize = isHalf ? 2 : 4;
    int64_t alignElem = ALIGN_BYTES / typeSize;

    int64_t totalBlocks = CeilDiv(totalNum, alignElem);
    if (totalBlocks <= 0) {
        tiling->totalNum = 0;
        tiling->blockFactor = alignElem;
        tiling->ubFactor = alignElem;
        tiling->value = 1.0f;
        const float* valuePtr = context->GetAttrs() ? context->GetAttrs()->GetAttrPointer<float>(0) : nullptr;
        if (valuePtr != nullptr) {
            tiling->value = *valuePtr;
        }
        context->SetBlockDim(1);
        context->SetTilingKey(GET_TPL_TILING_KEY(isHalf ? ADDCMUL_TPL_SCH_MODE_0 : ADDCMUL_TPL_SCH_MODE_1));
        return ge::GRAPH_SUCCESS;
    }

    // 小规模时减少核数：每核工作量过小时，核启动与每条搬运指令的固定开销占比过高。
    constexpr int64_t ELEMS_PER_CORE_TARGET = 2048;
    int64_t coreWanted = CeilDiv(totalNum, ELEMS_PER_CORE_TARGET);
    if (coreWanted < 1) {
        coreWanted = 1;
    }
    if (coreWanted < coreNum) {
        coreNum = coreWanted;
    }

    int64_t perCoreBlocks = CeilDiv(totalBlocks, coreNum);
    int64_t blockDim = CeilDiv(totalBlocks, perCoreBlocks);
    int64_t blockFactor = perCoreBlocks * alignElem;

    int64_t ubFactor = (blockFactor < MAX_UB_TILE_ELEMS) ? blockFactor : MAX_UB_TILE_ELEMS;
    ubFactor = FloorAlign(ubFactor, alignElem);
    if (ubFactor <= 0) {
        ubFactor = alignElem;
    }

    tiling->totalNum = totalNum;
    tiling->blockFactor = blockFactor;
    tiling->ubFactor = ubFactor;
    tiling->value = 1.0f;

    const float* valuePtr = context->GetAttrs() ? context->GetAttrs()->GetAttrPointer<float>(0) : nullptr;
    if (valuePtr != nullptr) {
        tiling->value = *valuePtr;
    }

    context->SetBlockDim(static_cast<uint32_t>(blockDim));
    uint64_t tilingKey = isHalf ? GET_TPL_TILING_KEY(ADDCMUL_TPL_SCH_MODE_0) : GET_TPL_TILING_KEY(ADDCMUL_TPL_SCH_MODE_1);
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