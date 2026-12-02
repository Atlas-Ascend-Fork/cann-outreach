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

constexpr uint32_t WS_SYS_SIZE = 0U;
constexpr int64_t TYPE_SIZE_FLOAT = 4;
constexpr int64_t TYPE_SIZE_HALF = 2;
constexpr int64_t MIN_ELEMS_PER_CORE = 4096;
constexpr int64_t SELECT_TEMP_SIZE = 8192; // Select 模式1/2 在 A2 上需要预留的 UB 临时区
constexpr int64_t CMP_ALIGN_ELEMS = 128;   // Compare 256B 对齐 + Select half 单 repeat 128 元素

static const gert::Shape g_vec_1_shape = {1};

static inline const gert::Shape EnsureNotScalar(const gert::Shape& in_shape)
{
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

static inline uint64_t SelectTilingKey(ge::DataType dtype)
{
    if (dtype == ge::DT_FLOAT16) {
        return GET_TPL_TILING_KEY(LESSEQUAL_TPL_SCH_MODE_0);
    }
    return GET_TPL_TILING_KEY(LESSEQUAL_TPL_SCH_MODE_1);
}

static ge::graphStatus LessEqualTilingFunc(gert::TilingContext* context)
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

    LessEqualTilingData* tiling = context->GetTilingData<LessEqualTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);

    const gert::StorageShape* inputShape = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputShape);
    const int64_t totalNum = static_cast<int64_t>(EnsureNotScalar(inputShape->GetOriginShape()).GetShapeSize());

    auto inputDesc = context->GetInputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputDesc);
    const ge::DataType dtype = inputDesc->GetDataType();
    OP_CHECK_IF(
        dtype != ge::DT_FLOAT && dtype != ge::DT_FLOAT16,
        OP_LOGE(context, "LessEqual only supports float32/float16, got dtype %d", static_cast<int32_t>(dtype)),
        return ge::GRAPH_FAILED);

    tiling->totalNum = totalNum;
    if (totalNum <= 0) {
        tiling->blockFactor = 0;
        tiling->ubFactor = 1;
        context->SetBlockDim(1);
        context->SetTilingKey(SelectTilingKey(dtype));
        return ge::GRAPH_SUCCESS;
    }

    const int64_t typeSize = (dtype == ge::DT_FLOAT) ? TYPE_SIZE_FLOAT : TYPE_SIZE_HALF;

    // 小数据量少核、大数据量多核；16384 元素 -> 4 核，每核 4096 元素
    int64_t realCoreNum = CeilDiv(totalNum, MIN_ELEMS_PER_CORE);
    if (realCoreNum > coreNum) {
        realCoreNum = coreNum;
    }
    if (realCoreNum < 1) {
        realCoreNum = 1;
    }
    if (realCoreNum > totalNum) {
        realCoreNum = totalNum;
    }

    const int64_t blockFactor = CeilDiv(totalNum, realCoreNum);

    // UB 预算：2 输入队列×2 块×sizeof(T) + 输出队列×2×1B
    //          + ones/sel 各 1 份 half + mask(1bit/元素)，并预留 Select 8KB 临时区
    const int64_t perElemBytes = 4 * typeSize + 7;
    int64_t ubFactor = 1;
    if (ubSize > static_cast<uint64_t>(SELECT_TEMP_SIZE)) {
        ubFactor = static_cast<int64_t>((ubSize - static_cast<uint64_t>(SELECT_TEMP_SIZE)) /
                                        static_cast<uint64_t>(perElemBytes));
    }
    if (ubFactor > blockFactor) {
        ubFactor = blockFactor;
    }
    // 对齐到 128 元素，保证 Compare count 256B 对齐且 Select half 为整 repeat
    ubFactor = (ubFactor / CMP_ALIGN_ELEMS) * CMP_ALIGN_ELEMS;
    if (ubFactor < CMP_ALIGN_ELEMS) {
        ubFactor = CMP_ALIGN_ELEMS;
    }

    tiling->blockFactor = blockFactor;
    tiling->ubFactor = ubFactor;

    context->SetBlockDim(static_cast<uint32_t>(realCoreNum));
    context->SetTilingKey(SelectTilingKey(dtype));
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForLessEqual([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

struct LessEqualCompileInfo {};

IMPL_OP_OPTILING(LessEqual).Tiling(LessEqualTilingFunc).TilingParse<LessEqualCompileInfo>(TilingParseForLessEqual);

} // namespace optiling
