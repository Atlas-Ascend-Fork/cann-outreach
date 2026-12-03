/*!
 * \file square_tiling.cpp
 * \brief Square 算子 Tiling 实现
 */

#include <algorithm>
#include <cstdint>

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
using Ops::Base::GetUbBlockSize;

constexpr uint32_t WS_SYS_SIZE = 0U;
// 每个核至少处理 4KB 数据，避免开核过多导致调度开销占比过高
constexpr int64_t MIN_BYTES_PER_CORE = 4096;
// 多核切分时，每个核的元素数对齐到 512，保证 GM 访问与负载均衡
constexpr int64_t BLOCK_ELEM_ALIGN = 512;
// UB 切分时按 256B 对齐，保证 Vector 指令效率
constexpr int64_t UB_ALIGN_BYTES = 256;
// 与 kernel 侧 TQue 的 BUFFER_NUM 保持一致（输入/输出各 double buffer）
constexpr int64_t QUEUE_BUFFER_NUM = 2;
// Vector 指令单次 repeat 最多 255 次，单块元素数不能超过该上限
constexpr int64_t MAX_REPEAT_TIMES = 255;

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

    auto inputShape = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputShape);
    auto inputDesc = context->GetInputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputDesc);

    const gert::Shape inShape = EnsureNotScalar(inputShape->GetStorageShape());
    int64_t totalNum = inShape.GetShapeSize();
    if (totalNum < 0) {
        totalNum = 0;
    }
    const int64_t dtypeSize = (inputDesc->GetDataType() == ge::DT_FLOAT16 ||
                               inputDesc->GetDataType() == ge::DT_BF16) ? 2 : 4;

    int64_t blockFactor = 1;
    int64_t ubFactor = 1;
    int64_t blockNum = 1;

    if (totalNum > 0) {
        // 1. 多核切分：每核至少 4KB 数据，元素数按 512 对齐
        int64_t usedCoreNum = CeilDiv(totalNum * dtypeSize, MIN_BYTES_PER_CORE);
        usedCoreNum = std::max<int64_t>(usedCoreNum, 1);
        usedCoreNum = std::min(usedCoreNum, coreNum);
        blockFactor = CeilAlign(CeilDiv(totalNum, usedCoreNum), BLOCK_ELEM_ALIGN);
        blockFactor = std::min(blockFactor, totalNum);
        blockNum = CeilDiv(totalNum, blockFactor);

        // 2. UB 切分：输入/输出各 double buffer，共 2 * QUEUE_BUFFER_NUM 份；
        //    按 256B 对齐，并保证单次 Mul 的 repeat 次数不超过 255
        const int64_t alignElem = UB_ALIGN_BYTES / dtypeSize;
        int64_t maxUbElem = static_cast<int64_t>(ubSize) /
                            (2 * QUEUE_BUFFER_NUM * dtypeSize);
        ubFactor = (maxUbElem / alignElem) * alignElem;
        ubFactor = std::min(ubFactor, MAX_REPEAT_TIMES * alignElem);
        ubFactor = std::min(ubFactor, blockFactor);
        ubFactor = std::max<int64_t>(ubFactor, 1);
    }

    tiling->totalNum = totalNum;
    tiling->blockFactor = blockFactor;
    tiling->ubFactor = ubFactor;

    context->SetBlockDim(blockNum);

    // 根据输入 dtype 选择 tilingKey（分派逻辑保持不变）
    uint64_t tilingKey;
    if (inputDesc->GetDataType() == ge::DT_FLOAT16 || inputDesc->GetDataType() == ge::DT_BF16) {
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