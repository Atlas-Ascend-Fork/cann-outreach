/*!
 * \file logaddexp_tiling.cpp
 * \brief Logaddexp 算子 Tiling 实现
 */

#include "register/op_def_registry.h"
#include "op_common/log/log.h"
#include "op_common/op_host/util/math_util.h"
#include "op_common/op_host/util/platform_util.h"
#include "../op_kernel/logaddexp_tiling_data.h"
#include "../op_kernel/logaddexp_tiling_key.h"

namespace optiling {

using Ops::Base::CeilDiv;
using Ops::Base::CeilAlign;
using Ops::Base::FloorDiv;
using Ops::Base::FloorAlign;

constexpr uint32_t WS_SYS_SIZE = 0U;
constexpr int64_t TYPE_SIZE = 4;
constexpr int64_t MAX_TILE = 7168;
// 每个核至少处理 4096 个元素，避免小规模输入启动过多核带来额外开销
constexpr int64_t MIN_ELEMS_PER_CORE = 4096;
// float32 下 8 个元素 = 32B，满足 DMA 最小对齐粒度
constexpr int64_t ALIGN_ELEMS = 8;
constexpr int64_t BUFFER_NUM = 2;
constexpr int64_t TENSOR_NUM = 3;
// UB 预留量，避免 TQue 元数据/同步开销导致 InitBuffer 越界
constexpr int64_t UB_RESERVED = 8192;

static const gert::Shape g_vec_1_shape = {1};

static inline const gert::Shape& EnsureNotScalar(const gert::Shape& in_shape) {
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

static ge::graphStatus GetShapeAttrsInfo(gert::TilingContext* context, int64_t& totalNum, ge::DataType& dataType)
{
    auto inputX = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputX);
    auto inputY = context->GetInputShape(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputY);
    auto outputZ = context->GetOutputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, outputZ);

    int64_t sizeX = EnsureNotScalar(inputX->GetStorageShape()).GetShapeSize();
    int64_t sizeY = EnsureNotScalar(inputY->GetStorageShape()).GetShapeSize();
    int64_t sizeZ = EnsureNotScalar(outputZ->GetStorageShape()).GetShapeSize();
    OP_CHECK_IF(
        sizeX != sizeY || sizeX != sizeZ,
        OP_LOGE(context, "Logaddexp: shape size mismatch: x=%ld, y=%ld, z=%ld", sizeX, sizeY, sizeZ),
        return ge::GRAPH_FAILED);

    auto inputDesc = context->GetInputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputDesc);
    dataType = inputDesc->GetDataType();
    OP_CHECK_IF(
        dataType != ge::DT_FLOAT,
        OP_LOGE(context, "Logaddexp: only float32 is supported"),
        return ge::GRAPH_FAILED);

    totalNum = sizeX;
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus LogaddexpTilingFunc(gert::TilingContext* context)
{
    uint64_t ubSize = 0;
    int64_t coreNum = 0;
    OP_CHECK_IF(
        GetPlatformInfo(context, ubSize, coreNum) != ge::GRAPH_SUCCESS,
        OP_LOGE(context, "GetPlatformInfo error"),
        return ge::GRAPH_FAILED);

    int64_t totalNum = 0;
    ge::DataType dataType = ge::DT_FLOAT;
    OP_CHECK_IF(
        GetShapeAttrsInfo(context, totalNum, dataType) != ge::GRAPH_SUCCESS,
        OP_LOGE(context, "GetShapeAttrsInfo error"),
        return ge::GRAPH_FAILED);

    OP_CHECK_IF(
        GetWorkspaceSize(context) != ge::GRAPH_SUCCESS,
        OP_LOGE(context, "GetWorkspaceSize error"),
        return ge::GRAPH_FAILED);

    LogaddexpTilingData* tiling = context->GetTilingData<LogaddexpTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);

    // 根据输入 dtype 选择 tilingKey（float32 -> mode 1）
    uint64_t tilingKey;
    if (dataType == ge::DT_FLOAT16 || dataType == ge::DT_BF16) {
        tilingKey = GET_TPL_TILING_KEY(LOGADDEXP_TPL_SCH_MODE_0);
    } else {
        tilingKey = GET_TPL_TILING_KEY(LOGADDEXP_TPL_SCH_MODE_1);
    }
    context->SetTilingKey(tilingKey);

    tiling->totalNum = totalNum;
    tiling->blockFactor = 1;
    tiling->ubFactor = 1;

    if (totalNum <= 0) {
        context->SetBlockDim(1);
        return ge::GRAPH_SUCCESS;
    }

    // 多核切分：小规模输入限制核数，降低核启动开销；大规模输入用满核
    int64_t usedCoreNum = CeilDiv(totalNum, MIN_ELEMS_PER_CORE);
    if (usedCoreNum > coreNum) {
        usedCoreNum = coreNum;
    }
    if (usedCoreNum < 1) {
        usedCoreNum = 1;
    }
    int64_t blockFactor = CeilAlign(CeilDiv(totalNum, usedCoreNum), ALIGN_ELEMS);
    usedCoreNum = CeilDiv(totalNum, blockFactor);

    // UB 切分：3 个张量 * 双缓冲 = 6 块，按 32B 对齐
    int64_t ubBudget = static_cast<int64_t>(ubSize) - UB_RESERVED;
    int64_t ubFactor = (ubBudget > 0) ? ubBudget / (TYPE_SIZE * TENSOR_NUM * BUFFER_NUM) : 0;
    if (ubFactor < ALIGN_ELEMS) {
        ubFactor = ALIGN_ELEMS;
    }
    ubFactor = FloorAlign(ubFactor, ALIGN_ELEMS);
    if (ubFactor > MAX_TILE) {
        ubFactor = MAX_TILE;
    }
    if (ubFactor > blockFactor) {
        ubFactor = blockFactor;
    }

    tiling->totalNum = totalNum;
    tiling->blockFactor = blockFactor;
    tiling->ubFactor = ubFactor;

    context->SetBlockDim(usedCoreNum);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForLogaddexp([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

struct LogaddexpCompileInfo {};

IMPL_OP_OPTILING(Logaddexp).Tiling(LogaddexpTilingFunc).TilingParse<LogaddexpCompileInfo>(TilingParseForLogaddexp);

} // namespace optiling
