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
    OP_CHECK_NULL_WITH_CONTEXT(context, context);
    uint64_t ubSize = 0;
    int64_t coreNum = 0;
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

    const auto* inputShape = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputShape);
    const int64_t totalNum = inputShape->GetStorageShape().GetShapeSize();
    OP_CHECK_IF(totalNum < 0, OP_LOGE(context, "Invalid input shape"), return ge::GRAPH_FAILED);

    float value = 1.0f;
    const auto* attrs = context->GetAttrs();
    if (attrs != nullptr) {
        const float* valPtr = attrs->GetAttrPointer<float>(0);
        if (valPtr != nullptr) {
            value = *valPtr;
        }
    }

    constexpr int64_t ALIGN_ELEMS = 64;
    constexpr int64_t DEFAULT_UB_FACTOR = 2048;
    constexpr int64_t MIN_CORE_ELEMS = 2048;

    int64_t usedCores = 1;
    int64_t blockFactor = totalNum;
    int64_t ubFactor = DEFAULT_UB_FACTOR;

    if (totalNum == 0) {
        usedCores = 1;
        blockFactor = 0;
        ubFactor = ALIGN_ELEMS;
    } else {
        const int64_t totalChunks = CeilDiv(totalNum, ALIGN_ELEMS);
        const int64_t maxCoresByLoad = CeilDiv(totalNum, MIN_CORE_ELEMS);
        usedCores = coreNum;
        if (usedCores > totalChunks) {
            usedCores = totalChunks;
        }
        if (usedCores > maxCoresByLoad) {
            usedCores = maxCoresByLoad;
        }
        if (usedCores < 1) {
            usedCores = 1;
        }
        const int64_t chunksPerCore = CeilDiv(totalChunks, usedCores);
        blockFactor = chunksPerCore * ALIGN_ELEMS;
        usedCores = CeilDiv(totalNum, blockFactor);

        // 3 VECIN + 1 VECOUT double-buffered (up to 32B/elem) + 2 fp32 TBuf (8B/elem) = 40B/elem max
        const int64_t safeUbBytes =
            (ubSize > 16384U) ? static_cast<int64_t>(ubSize - 16384U) : static_cast<int64_t>(ubSize);
        int64_t maxUbElems = FloorAlign(safeUbBytes / 40, ALIGN_ELEMS);
        if (maxUbElems < ALIGN_ELEMS) {
            maxUbElems = ALIGN_ELEMS;
        }
        ubFactor = (maxUbElems < DEFAULT_UB_FACTOR) ? maxUbElems : DEFAULT_UB_FACTOR;
        const int64_t alignedBlock = CeilAlign(blockFactor, ALIGN_ELEMS);
        if (ubFactor > alignedBlock && alignedBlock >= ALIGN_ELEMS) {
            ubFactor = alignedBlock;
        }
    }

    tiling->totalNum = totalNum;
    tiling->blockFactor = blockFactor;
    tiling->ubFactor = ubFactor;
    tiling->value = value;
    tiling->reserved = 0.0f;

    context->SetBlockDim(static_cast<uint32_t>(usedCores));

    // 根据输入 dtype 选择 tilingKey
    uint64_t tilingKey;
    auto inputDesc = context->GetInputDesc(0);
    if (inputDesc != nullptr && (inputDesc->GetDataType() == ge::DT_FLOAT16 || inputDesc->GetDataType() == ge::DT_BF16)) {
        tilingKey = GET_TPL_TILING_KEY(ADDCMUL_TPL_SCH_MODE_0);
    } else {
        tilingKey = GET_TPL_TILING_KEY(ADDCMUL_TPL_SCH_MODE_1);
    }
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
