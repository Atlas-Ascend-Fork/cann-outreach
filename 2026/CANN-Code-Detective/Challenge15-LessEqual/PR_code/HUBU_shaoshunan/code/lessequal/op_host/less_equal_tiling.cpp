/*!
 * \file less_equal_tiling.cpp
 * \brief LessEqual 算子 Tiling 实现
 */

#include "register/op_def_registry.h"
#include "op_common/log/log.h"
#include "op_common/op_host/util/math_util.h"
#include "op_common/op_host/util/platform_util.h"
#include "../op_kernel/less_equal_tiling_data.h"
#include "../op_kernel/less_equal_tiling_key.h"

namespace optiling {

using Ops::Base::CeilDiv;
using Ops::Base::CeilAlign;
using Ops::Base::FloorAlign;

constexpr uint32_t WS_SYS_SIZE = 0U;
constexpr int64_t BUFFER_NUM = 2;
constexpr int64_t CORE_NUM = 8;
// 每核分块按 256 个元素对齐，保证 DataCopy / Compare 的 32 字节对齐要求
constexpr int64_t ALIGN_NUM = 256;
constexpr int64_t RESERVED_UB_SIZE = 1024;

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

static ge::graphStatus LessEqualTilingFunc(gert::TilingContext* context)
{
    uint64_t ubSize;
    int64_t platformCoreNum;
    OP_CHECK_IF(
        GetPlatformInfo(context, ubSize, platformCoreNum) != ge::GRAPH_SUCCESS,
        OP_LOGE(context, "GetPlatformInfo error"),
        return ge::GRAPH_FAILED);

    OP_CHECK_IF(
        GetWorkspaceSize(context) != ge::GRAPH_SUCCESS,
        OP_LOGE(context, "GetWorkspaceSize error"),
        return ge::GRAPH_FAILED);

    auto inputDesc = context->GetInputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputDesc);
    const ge::DataType dataType = inputDesc->GetDataType();
    OP_CHECK_IF(
        dataType != ge::DT_FLOAT && dataType != ge::DT_FLOAT16,
        OP_LOGE(context, "LessEqual only supports float32/float16"),
        return ge::GRAPH_FAILED);

    const gert::StorageShape* x1Shape = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, x1Shape);
    int64_t totalNum = 1;
    const auto& storageShape = x1Shape->GetStorageShape();
    for (size_t i = 0; i < storageShape.GetDimNum(); ++i) {
        totalNum *= storageShape.GetDim(i);
    }
    OP_CHECK_IF(totalNum <= 0, OP_LOGE(context, "totalNum must be positive"), return ge::GRAPH_FAILED);

    const int64_t typeSize = (dataType == ge::DT_FLOAT) ? static_cast<int64_t>(sizeof(float))
                                                        : static_cast<int64_t>(sizeof(uint16_t));

    // 多核切分：固定使用 CORE_NUM 个核，每核处理 blockFactor 个元素，末尾核按实际长度处理
    int64_t blockFactor = CeilAlign(CeilDiv(totalNum, CORE_NUM), ALIGN_NUM);

    // 单次 UB 循环可处理的元素数：x1/x2/y 双缓冲 + Compare mask + 全 1 向量 + Select 结果 + Cast 中转
    int64_t perElemBytes = BUFFER_NUM * typeSize * 2 + BUFFER_NUM + typeSize * 2 + 1;
    if (dataType == ge::DT_FLOAT) {
        perElemBytes += static_cast<int64_t>(sizeof(uint16_t));
    }
    int64_t maxUbFactor = FloorAlign((static_cast<int64_t>(ubSize) - RESERVED_UB_SIZE) / perElemBytes, ALIGN_NUM);
    if (maxUbFactor < ALIGN_NUM) {
        maxUbFactor = ALIGN_NUM;
    }
    int64_t ubFactor = blockFactor < maxUbFactor ? blockFactor : maxUbFactor;
    ubFactor = FloorAlign(ubFactor, ALIGN_NUM);
    if (ubFactor < ALIGN_NUM) {
        ubFactor = ALIGN_NUM;
    }

    LessEqualTilingData* tiling = context->GetTilingData<LessEqualTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);
    tiling->totalNum = totalNum;
    tiling->blockFactor = blockFactor;
    tiling->ubFactor = ubFactor;

    context->SetBlockDim(static_cast<uint32_t>(CORE_NUM));

    uint64_t tilingKey;
    if (dataType == ge::DT_FLOAT16 || dataType == ge::DT_BF16) {
        tilingKey = GET_TPL_TILING_KEY(LESSEQUAL_TPL_SCH_MODE_0);
    } else {
        tilingKey = GET_TPL_TILING_KEY(LESSEQUAL_TPL_SCH_MODE_1);
    }
    context->SetTilingKey(tilingKey);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForLessEqual([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

struct LessEqualCompileInfo {};

IMPL_OP_OPTILING(LessEqual).Tiling(LessEqualTilingFunc).TilingParse<LessEqualCompileInfo>(TilingParseForLessEqual);

} // namespace optiling
