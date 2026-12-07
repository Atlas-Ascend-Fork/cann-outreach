/*!
 * \file logaddexp_tiling.cpp
 * \brief Logaddexp 算子 Tiling 实现
 */

#include <algorithm>
#include <cstdlib>

#include "register/op_def_registry.h"
#include "op_common/log/log.h"
#include "op_common/op_host/util/math_util.h"
#include "op_common/op_host/util/platform_util.h"
#include "../op_kernel/logaddexp_tiling_data.h"
#include "../op_kernel/logaddexp_tiling_key.h"

namespace optiling {

using Ops::Base::CeilDiv;
using Ops::Base::CeilAlign;
using Ops::Base::FloorAlign;

constexpr uint32_t WS_SYS_SIZE = 0U;
constexpr int64_t TYPE_SIZE = 4;
// 每核 GM 起点按 512B(fp32 128 元素) 对齐
constexpr int64_t ALIGN_ELEM = 128;
// 小 shape 用完即弃的核数下限：每核至少处理 2048 元素(每输入 8KB)
constexpr int64_t MIN_ELEMS_PER_CORE = 2048;
// UB buffer 初值：6144 元素 = 24KB，3 队列 x 2 深度 = 144KB < 192KB
constexpr int64_t PREFERRED_UB_FACTOR = 6144;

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

// 开发期调参用；比赛环境不会设置这些变量，行为即默认值
static int64_t EnvInt(const char* name, int64_t defaultValue)
{
    const char* value = std::getenv(name);
    if (value == nullptr || value[0] == '\0') {
        return defaultValue;
    }
    char* end = nullptr;
    const long long parsed = std::strtoll(value, &end, 10);
    return (end != value && parsed > 0) ? static_cast<int64_t>(parsed) : defaultValue;
}

static ge::graphStatus LogaddexpTilingFunc(gert::TilingContext* context)
{
    uint64_t ubSize;
    int64_t coreNumAiv;
    OP_CHECK_IF(
        GetPlatformInfo(context, ubSize, coreNumAiv) != ge::GRAPH_SUCCESS,
        OP_LOGE(context, "GetPlatformInfo error"),
        return ge::GRAPH_FAILED);
    OP_CHECK_IF(
        GetWorkspaceSize(context) != ge::GRAPH_SUCCESS,
        OP_LOGE(context, "GetWorkspaceSize error"),
        return ge::GRAPH_FAILED);

    const gert::StorageShape* xShape = context->GetInputShape(0);
    const gert::StorageShape* yShape = context->GetInputShape(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, xShape);
    OP_CHECK_NULL_WITH_CONTEXT(context, yShape);
    const int64_t totalNum = xShape->GetStorageShape().GetShapeSize();
    const int64_t totalNumY = yShape->GetStorageShape().GetShapeSize();
    OP_CHECK_IF(totalNum != totalNumY, OP_LOGE(context, "x/y element count mismatch"), return ge::GRAPH_FAILED);
    OP_CHECK_IF(totalNum < 0, OP_LOGE(context, "negative element count"), return ge::GRAPH_FAILED);

    const int64_t minElemsPerCore = EnvInt("LOGADDEXP_MIN_ELEMS", MIN_ELEMS_PER_CORE);
    int64_t coreNum = 1;
    if (totalNum > 0) {
        const int64_t wanted = CeilDiv(totalNum, minElemsPerCore);
        coreNum = std::min<int64_t>(coreNumAiv, std::max<int64_t>(1, wanted));
    }
    int64_t blockFactor = CeilAlign(CeilDiv(totalNum, coreNum), ALIGN_ELEM);
    if (blockFactor < ALIGN_ELEM) {
        blockFactor = ALIGN_ELEM;
    }

    // 3 个队列 x 双缓冲 = 6 个 tile 驻留 UB
    int64_t ubLimit = FloorAlign(static_cast<int64_t>(ubSize) / (3 * 2 * TYPE_SIZE), ALIGN_ELEM);
    if (ubLimit < ALIGN_ELEM) {
        ubLimit = ALIGN_ELEM;
    }
    const int64_t preferredUb = EnvInt("LOGADDEXP_UB", PREFERRED_UB_FACTOR);
    const int64_t ubFactor = std::min<int64_t>(preferredUb, std::min<int64_t>(blockFactor, ubLimit));
    const int64_t blockNum = totalNum > 0 ? CeilDiv(totalNum, blockFactor) : 1;

    LogaddexpTilingData* tiling = context->GetTilingData<LogaddexpTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);
    tiling->totalNum = totalNum;
    tiling->blockFactor = blockFactor;
    tiling->ubFactor = ubFactor;

    context->SetBlockDim(static_cast<uint32_t>(blockNum));

    // 实测 vexp+vln 精确链在 910B3 上全面快于多项式近似，默认精确版；
    // LOGADDEXP_ALGO=1 可切多项式版（A/B 用）
    const char* algo = std::getenv("LOGADDEXP_ALGO");
    const bool usePoly = (algo != nullptr && algo[0] == '1');
    const uint64_t tilingKey = usePoly ? GET_TPL_TILING_KEY(LOGADDEXP_TPL_SCH_MODE_1)
                                       : GET_TPL_TILING_KEY(LOGADDEXP_TPL_SCH_MODE_0);
    context->SetTilingKey(tilingKey);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForLogaddexp([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

struct LogaddexpCompileInfo {};

IMPL_OP_OPTILING(Logaddexp).Tiling(LogaddexpTilingFunc).TilingParse<LogaddexpCompileInfo>(TilingParseForLogaddexp);

} // namespace optiling
