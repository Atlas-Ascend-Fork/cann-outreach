/*!
 * \file square_tiling.cpp
 * \brief Square 算子 Tiling 实现
 */

#include "register/op_def_registry.h"
#include "op_common/log/log.h"
#include "op_common/op_host/util/math_util.h"
#include "op_common/op_host/util/platform_util.h"
#include "../op_kernel/square_tiling_data.h"
#include "../op_kernel/square_tiling_key.h"

namespace optiling {

using Ops::Base::CeilDiv;
using Ops::Base::CeilAlign;
using Ops::Base::FloorDiv;
using Ops::Base::FloorAlign;

constexpr uint32_t WS_SYS_SIZE = 0U;
constexpr int64_t TYPE_SIZE = 4;
constexpr int64_t HALF_TYPE_SIZE = 2;
constexpr int64_t BUFFER_NUM = 2;            // 输入/输出队列各 2 块 buffer（double buffer）
constexpr int64_t MIN_BYTES_PER_CORE = 2048; // 每核至少处理 2KB 数据，尽量多核并行
constexpr int64_t BLOCK_ALIGN_BYTES = 512;   // 多核切分按 512B 对齐（910B 最优 DMA 粒度）
constexpr int64_t UB_ALIGN_BYTES = 512;      // UB 切分按 512B 对齐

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

static ge::graphStatus SquareTilingFunc(gert::TilingContext* context)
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

    SquareTilingData* tiling = context->GetTilingData<SquareTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);

    // 获取输入元素总数（标量按 {1} 处理）
    auto inputShape = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputShape);
    gert::Shape inputShapeVec = EnsureNotScalar(inputShape->GetStorageShape());
    int64_t totalNum = inputShapeVec.GetShapeSize();

    // 按 dtype 选择元素字节数：float16 -> 2，float32 -> 4
    auto inputDescInfo = context->GetInputDesc(0);
    int64_t typeSize = TYPE_SIZE;
    if (inputDescInfo != nullptr && inputDescInfo->GetDataType() == ge::DT_FLOAT16) {
        typeSize = HALF_TYPE_SIZE;
    }

    if (totalNum <= 0) {
        // 空 Tensor：单核启动，避免除零
        tiling->totalNum = 0;
        tiling->blockFactor = 0;
        tiling->ubFactor = 0;
        context->SetBlockDim(1);
    } else {
        tiling->totalNum = totalNum;

        // 多核切分：每核至少处理 2KB 数据；blockFactor 按 512B 对齐，
        // 保证每核 GM 起始偏移满足 910B 最优 DMA 粒度
        int64_t maxUsableCores = CeilDiv(totalNum * typeSize, MIN_BYTES_PER_CORE);
        int64_t usedCoreNum = (coreNum < maxUsableCores) ? coreNum : maxUsableCores;
        if (usedCoreNum <= 0) {
            usedCoreNum = 1;
        }
        int64_t blockAlignElems = BLOCK_ALIGN_BYTES / typeSize;
        tiling->blockFactor = CeilAlign(CeilDiv(totalNum, usedCoreNum), blockAlignElems);
        int64_t realCoreNum = CeilDiv(totalNum, tiling->blockFactor);

        // UB 切分：输入/输出两个队列各 BUFFER_NUM 块 buffer，按元素均分 UB 并按 512B 向下对齐
        int64_t ubAlignElems = UB_ALIGN_BYTES / typeSize;
        int64_t ubFactor = FloorAlign(
            FloorDiv(static_cast<int64_t>(ubSize) / typeSize, BUFFER_NUM * 2), ubAlignElems);
        OP_CHECK_IF(ubFactor <= 0, OP_LOGE(context, "ubFactor is invalid"), return ge::GRAPH_FAILED);
        tiling->ubFactor = ubFactor;

        context->SetBlockDim(realCoreNum);
    }

    // 根据输入 dtype 选择 tilingKey
    uint64_t tilingKey;
    auto inputDesc = context->GetInputDesc(0);
    if (inputDesc != nullptr && (inputDesc->GetDataType() == ge::DT_FLOAT16 || inputDesc->GetDataType() == ge::DT_BF16)) {
        tilingKey = GET_TPL_TILING_KEY(SQUARE_TPL_SCH_MODE_0);
    } else {
        tilingKey = GET_TPL_TILING_KEY(SQUARE_TPL_SCH_MODE_1);
    }
    context->SetTilingKey(tilingKey);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForSquare([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

struct SquareCompileInfo {};

IMPL_OP_OPTILING(Square).Tiling(SquareTilingFunc).TilingParse<SquareCompileInfo>(TilingParseForSquare);

} // namespace optiling
