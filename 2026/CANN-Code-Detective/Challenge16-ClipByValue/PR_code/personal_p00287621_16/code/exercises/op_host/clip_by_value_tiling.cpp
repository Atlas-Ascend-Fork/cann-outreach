/*!
 * \file clip_by_value_tiling.cpp
 * \brief ClipByValue Tiling 实现（p00287621 独立实现）
 *
 * 切分策略：
 *   1) totalLength = 输入 shape 各维相乘；三输入元素数必须一致；
 *   2) 以 2048 元素为单核起步粒度递增核数，直至平台 AIV 核数上限；
 *      blockLength = ceil(totalLength / 核数)，末核在 kernel 侧钳位；
 *   3) tileLength = min(blockLength, UB 容量)，UB 预算按
 *      「三条 VECIN + 一条 VECOUT 队列 x BUFFER_NUM(2) x sizeof(T)」
 *      折算（无临时缓冲），另预留 1KB 系统余量；
 *   4) tilingKey 按 dtype 选择 half / float 模板实例，workspace 为 0。
 */

#include "register/op_def_registry.h"
#include "op_common/log/log.h"
#include "op_common/op_host/util/platform_util.h"
#include <algorithm>
#include <cstdint>
#include <limits>
#include "../op_kernel/clip_by_value_tiling_data.h"
#include "../op_kernel/clip_by_value_tiling_key.h"

namespace optiling {

constexpr uint32_t WS_SYS_SIZE = 0U;
constexpr int64_t MIN_ELEMS_PER_CORE = 2048; // 单核起步粒度，元素数不足时不增加核
constexpr int64_t UB_RESERVE_BYTES = 1024;   // UB 系统预留
constexpr int64_t UB_QUEUE_DEPTH = 2;        // 与 kernel 侧 BUFFER_NUM 一致的双缓冲深度
constexpr int64_t FP16_TYPE_SIZE = 2;
constexpr int64_t FP32_TYPE_SIZE = 4;

static const gert::Shape g_vec_1_shape = {1};

static inline const gert::Shape EnsureNotScalar(const gert::Shape& inShape)
{
    return inShape.GetDimNum() == 0 ? g_vec_1_shape : inShape;
}

static ge::graphStatus GetPlatformInfo(gert::TilingContext* context, uint64_t& ubSize, int64_t& coreNum)
{
    fe::PlatFormInfos* platformInfoPtr = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfoPtr);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfoPtr);
    coreNum = ascendcPlatform.GetCoreNumAiv();
    OP_CHECK_IF(coreNum <= 0, OP_LOGE(context, "coreNum is 0"), return ge::GRAPH_FAILED);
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

static inline int64_t CountElems(const gert::Shape& dims)
{
    int64_t n = 1;
    for (size_t i = 0; i < dims.GetDimNum(); ++i) {
        n *= dims.GetDim(i);
    }
    return n;
}

static ge::graphStatus ClipByValueTilingFunc(gert::TilingContext* context)
{
    auto inputDesc = context->GetInputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputDesc);
    const auto dtype = inputDesc->GetDataType();
    OP_CHECK_IF(dtype != ge::DT_FLOAT && dtype != ge::DT_FLOAT16,
        OP_LOGE(context, "ClipByValue only supports float32 and float16"), return ge::GRAPH_FAILED);
    // 三输入 dtype 必须一致，否则 kernel 侧按统一 dtype 解释地址会读错数据
    auto minDesc = context->GetInputDesc(1);
    auto maxDesc = context->GetInputDesc(2);
    OP_CHECK_NULL_WITH_CONTEXT(context, minDesc);
    OP_CHECK_NULL_WITH_CONTEXT(context, maxDesc);
    OP_CHECK_IF(minDesc->GetDataType() != dtype || maxDesc->GetDataType() != dtype,
        OP_LOGE(context, "x/clip_value_min/clip_value_max dtypes differ"), return ge::GRAPH_FAILED);
    const int64_t typeSize = (dtype == ge::DT_FLOAT16) ? FP16_TYPE_SIZE : FP32_TYPE_SIZE;

    const gert::StorageShape* shX = context->GetInputShape(0);
    const gert::StorageShape* shMin = context->GetInputShape(1);
    const gert::StorageShape* shMax = context->GetInputShape(2);
    OP_CHECK_NULL_WITH_CONTEXT(context, shX);
    OP_CHECK_NULL_WITH_CONTEXT(context, shMin);
    OP_CHECK_NULL_WITH_CONTEXT(context, shMax);
    const int64_t totalX = CountElems(EnsureNotScalar(shX->GetStorageShape()));
    const int64_t totalMin = CountElems(EnsureNotScalar(shMin->GetStorageShape()));
    const int64_t totalMax = CountElems(EnsureNotScalar(shMax->GetStorageShape()));
    OP_CHECK_IF(totalX < 0 || totalMin < 0 || totalMax < 0,
        OP_LOGE(context, "element count overflow"), return ge::GRAPH_FAILED);
    OP_CHECK_IF(totalX != totalMin || totalX != totalMax,
        OP_LOGE(context, "x/clip_value_min/clip_value_max element counts differ"),
        return ge::GRAPH_FAILED);
    const int64_t totalLength = totalX;

    uint64_t ubSize = 0;
    int64_t coreNum = 0;
    OP_CHECK_IF(GetPlatformInfo(context, ubSize, coreNum) != ge::GRAPH_SUCCESS,
        OP_LOGE(context, "GetPlatformInfo error"), return ge::GRAPH_FAILED);
    OP_CHECK_IF(GetWorkspaceSize(context) != ge::GRAPH_SUCCESS,
        OP_LOGE(context, "GetWorkspaceSize error"), return ge::GRAPH_FAILED);

    auto rawTilingData = context->GetRawTilingData();
    OP_CHECK_NULL_WITH_CONTEXT(context, rawTilingData);
    OP_CHECK_IF(rawTilingData->GetCapacity() < sizeof(ClipByValueTilingData),
        OP_LOGE(context, "tiling buffer too small"), return ge::GRAPH_FAILED);
    ClipByValueTilingData* tiling = context->GetTilingData<ClipByValueTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);

    // 单核起步粒度 2048 元素，核数随元素量递增，上限为平台 AIV 核数
    int64_t usedCores = (totalLength + MIN_ELEMS_PER_CORE - 1) / MIN_ELEMS_PER_CORE;
    usedCores = std::min(coreNum, std::max<int64_t>(usedCores, 1));

    // 单核块长向上取整；末核长度由 kernel 按 totalLength 钳位
    int64_t blockLength = (totalLength + usedCores - 1) / usedCores;

    // UB 预算：4 条队列 x 双缓冲(2) x sizeof(T) / 元素，另留 1KB 余量
    const int64_t bytesPerElem = 4 * UB_QUEUE_DEPTH * typeSize;
    const int64_t capElems = (static_cast<int64_t>(ubSize) - UB_RESERVE_BYTES) / bytesPerElem;
    OP_CHECK_IF(capElems <= 0, OP_LOGE(context, "UB tile size is 0"), return ge::GRAPH_FAILED);
    int64_t tileLength = std::min(blockLength, capElems);
    if (tileLength < 1) {
        tileLength = 1;
    }

    tiling->totalLength = totalLength;
    tiling->blockLength = blockLength;
    tiling->tileLength = tileLength;
    rawTilingData->SetDataSize(sizeof(ClipByValueTilingData));

    if (totalLength == 0) {
        context->SetBlockDim(1);
    } else {
        context->SetBlockDim(static_cast<uint32_t>(usedCores));
    }
    context->SetTilingKey(dtype == ge::DT_FLOAT16 ? GET_TPL_TILING_KEY(CLIPBYVALUE_TPL_SCH_MODE_0)
                                                  : GET_TPL_TILING_KEY(CLIPBYVALUE_TPL_SCH_MODE_1));
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForClipByValue([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

struct ClipByValueCompileInfo {};

IMPL_OP_OPTILING(ClipByValue).Tiling(ClipByValueTilingFunc).TilingParse<ClipByValueCompileInfo>(TilingParseForClipByValue);

} // namespace optiling
