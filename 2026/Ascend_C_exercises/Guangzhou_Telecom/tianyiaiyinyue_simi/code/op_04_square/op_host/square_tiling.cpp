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
using Ops::Base::GetUbBlockSize;

constexpr uint32_t WS_SYS_SIZE = 0U;
constexpr int64_t TYPE_SIZE = 4;
constexpr int64_t MIN_SPLIT_THRESHOLD = 1024;
constexpr int64_t MAX_UINT32 = 0xFFFFFFFFLL;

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

    // 获取输入 shape 与 dtype
    auto inputShapePtr = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputShapePtr);
    gert::Shape inputShape = EnsureNotScalar(inputShapePtr->GetStorageShape());
    int64_t totalNum = inputShape.GetShapeSize();
    OP_CHECK_IF(
        totalNum > MAX_UINT32,
        OP_LOGE(context, "Square totalNum exceeds uint32 range"), return ge::GRAPH_FAILED);

    auto inputDesc = context->GetInputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputDesc);
    ge::DataType dataType = inputDesc->GetDataType();
    OP_CHECK_IF(
        dataType != ge::DT_FLOAT && dataType != ge::DT_FLOAT16,
        OP_LOGE(context, "Square only supports float32 and float16"), return ge::GRAPH_FAILED);

    int64_t elemBytes = (dataType == ge::DT_FLOAT) ? 4 : 2;

    SquareTilingData* tiling = context->GetTilingData<SquareTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);

    tiling->totalNum = static_cast<uint32_t>(totalNum);
    if (totalNum == 0) {
        // 空 Tensor 保护，避免除零
        tiling->blockFactor = 1;
        tiling->ubFactor = 256;
        context->SetBlockDim(1);
    } else {
        // 多核切分：µs 级小算子的头开销随核数增长（核启动、同地址 TilingData 访问等），
        // 按“每核至少 16KB”降核数；block 按 512 元素对齐（910B 上 512B 对齐带宽最优）。
        constexpr int64_t MIN_TILING_BYTES_PER_CORE = 16384;
        constexpr int64_t ELEM_ALIGN_FACTOR = 512;
        int64_t needCoreNum = CeilDiv(totalNum * elemBytes, MIN_TILING_BYTES_PER_CORE);
        int64_t usedCoreNum = (needCoreNum < coreNum) ? needCoreNum : coreNum;
        if (usedCoreNum < 1) {
            usedCoreNum = 1;
        }
        int64_t blockFactor = CeilAlign(CeilDiv(totalNum, usedCoreNum), ELEM_ALIGN_FACTOR);
        usedCoreNum = CeilDiv(totalNum, blockFactor);
        context->SetBlockDim(usedCoreNum);
        tiling->blockFactor = static_cast<uint32_t>(blockFactor);

        // UB 切分：输入/输出队列各 BUFFER_NUM=2 双缓冲，共 4 份 tile，按 512B 对齐
        constexpr int64_t UB_TILE_NUM = 4;
        constexpr int64_t UB_ALIGN_BYTES = 512;
        int64_t alignElem = UB_ALIGN_BYTES / elemBytes;
        int64_t ubFactor = FloorAlign(
            FloorDiv(static_cast<int64_t>(ubSize) / elemBytes, UB_TILE_NUM), alignElem);

        // 每核只开 1 个尽量大的 tile：减少 DMA 下发次数，跨核之间已能自然重叠
        // load/compute/store；仅当数据量超过 UB tile 时才拆成多 tile 并由 kernel 预取流水。
        if (ubFactor > blockFactor) {
            ubFactor = blockFactor;
        }
        tiling->ubFactor = static_cast<uint32_t>((ubFactor > 0) ? ubFactor : alignElem);
    }

    // 根据输入 dtype 选择 tilingKey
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
