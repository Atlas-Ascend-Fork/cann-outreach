/*!
 * \file abs_tiling.cpp
 * \brief Abs 算子 Tiling 实现
 */

#include "register/op_def_registry.h"
#include "op_common/log/log.h"
#include "op_common/op_host/util/math_util.h"
#include "op_common/op_host/util/platform_util.h"
#include "../op_kernel/abs_tiling_data.h"
#include "../op_kernel/abs_tiling_key.h"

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

static ge::graphStatus AbsTilingFunc(gert::TilingContext* context)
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

    // ---------- 取输入 shape（TilingContext 返回 StorageShape*，用 GetShape 取逻辑 shape） ----------
    const gert::StorageShape* inputStorageShape = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputStorageShape);
    // EnsureNotScalar 返回的是值，直接按值保存，避免绑定临时引用
    const gert::Shape inputShape = EnsureNotScalar(inputStorageShape->GetShape());
    int64_t totalNum = inputShape.GetShapeSize();
    if (totalNum < 0) {
        totalNum = 0;
    }

    // ---------- dtype 决定 typeSize ----------
    int64_t typeSize = TYPE_SIZE;
    auto inputDesc = context->GetInputDesc(0);
    if (inputDesc != nullptr) {
        auto dtype = inputDesc->GetDataType();
        if (dtype == ge::DT_FLOAT16 || dtype == ge::DT_BF16) {
            typeSize = 2;
        }
    }

    // ---------- 32B 对齐元素数 ----------
    constexpr int64_t BLOCK_ALIGN_BYTES = 32;
    int64_t alignNum = BLOCK_ALIGN_BYTES / typeSize;
    if (alignNum <= 0) {
        alignNum = 1;
    }

    // ---------- 计算 blockFactor / usedCoreNum / ubFactor ----------
    int64_t blockFactor;
    int64_t usedCoreNum;
    int64_t ubFactor;

    if (totalNum <= 0) {
        // 空 tensor：单核兜底
        blockFactor = alignNum;
        usedCoreNum = 1;
        ubFactor    = alignNum;
    } else {
        blockFactor = CeilAlign(CeilDiv(totalNum, coreNum), alignNum);
        if (blockFactor <= 0) {
            blockFactor = alignNum;
        }
        usedCoreNum = CeilDiv(totalNum, blockFactor);
        if (usedCoreNum <= 0) {
            usedCoreNum = 1;
        }
        if (usedCoreNum > coreNum) {
            usedCoreNum = coreNum;
        }

        // kernel 里 inputQueueX / outputQueueY 都是 BUFFER_NUM(2) 双缓冲
        // 每核 UB 峰值 = 2(in)*ubFactor*typeSize + 2(out)*ubFactor*typeSize
        constexpr int64_t BUF_FACTOR = 4;
        int64_t ubFactorMax = static_cast<int64_t>(ubSize) / (typeSize * BUF_FACTOR);
        ubFactorMax = FloorAlign(ubFactorMax, alignNum);
        if (ubFactorMax <= 0) {
            ubFactorMax = alignNum;
        }
        ubFactor = (ubFactorMax < blockFactor) ? ubFactorMax : blockFactor;
    }

    // ---------- 落盘 tiling ----------
    AbsTilingData* tiling = context->GetTilingData<AbsTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);

    tiling->totalNum    = totalNum;
    tiling->blockFactor = blockFactor;
    tiling->ubFactor    = ubFactor;

    context->SetBlockDim(usedCoreNum);

    // ---------- tilingKey（保持原模板逻辑：half → MODE_0，其余 → MODE_1） ----------
    uint64_t tilingKey;
    if (inputDesc != nullptr &&
        (inputDesc->GetDataType() == ge::DT_FLOAT16 || inputDesc->GetDataType() == ge::DT_BF16)) {
        tilingKey = GET_TPL_TILING_KEY(ABS_TPL_SCH_MODE_0);
    } else {
        tilingKey = GET_TPL_TILING_KEY(ABS_TPL_SCH_MODE_1);
    }
    context->SetTilingKey(tilingKey);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForAbs([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

struct AbsCompileInfo {};

IMPL_OP_OPTILING(Abs).Tiling(AbsTilingFunc).TilingParse<AbsCompileInfo>(TilingParseForAbs);

} // namespace optiling