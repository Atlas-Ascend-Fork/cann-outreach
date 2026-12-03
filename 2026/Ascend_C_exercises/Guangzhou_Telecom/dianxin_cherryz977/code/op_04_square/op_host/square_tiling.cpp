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
constexpr int64_t TYPE_SIZE = 4;
constexpr int64_t MIN_SPLIT_THRESHOLD = 1024;  // 每个核至少处理的元素数
constexpr int64_t BLOCK_ALIGN_ELEM = 512;      // 多核切分元素对齐
constexpr int64_t UB_ALIGN_BYTES = 256;        // UB 切分 256B 对齐
constexpr int64_t UB_RESERVE_BYTES = 8 * 1024; // UB 预留空间
constexpr int64_t KERNEL_BUFFER_NUM = 2;       // 与 op_kernel/square.h 中 BUFFER_NUM 保持一致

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

    // 输入 dtype：决定 tilingKey 与元素字节数（本算子支持 float16 / float32）
    auto inputDesc = context->GetInputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputDesc);
    ge::DataType inputDtype = inputDesc->GetDataType();
    int64_t dtypeSize = (inputDtype == ge::DT_FLOAT16 || inputDtype == ge::DT_BF16) ? 2 : TYPE_SIZE;

    // 逐元素算子：输入输出同 shape，展平为 1D 处理
    auto inputShape = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputShape);
    int64_t totalNum = EnsureNotScalar(inputShape->GetStorageShape()).GetShapeSize();
    OP_CHECK_IF(totalNum < 0, OP_LOGE(context, "input shape size is invalid"), return ge::GRAPH_FAILED);

    int64_t ubAlignElem = std::max<int64_t>(UB_ALIGN_BYTES / dtypeSize, 1);
    int64_t usedCoreNum = 1;
    int64_t blockFactor = 1;
    int64_t ubFactor = ubAlignElem;
    if (totalNum > 0) {
        // 多核切分：每核至少 MIN_SPLIT_THRESHOLD 个元素，blockFactor 按 512 元素对齐
        usedCoreNum = std::min<int64_t>(std::max<int64_t>(CeilDiv(totalNum, MIN_SPLIT_THRESHOLD), 1), coreNum);
        blockFactor = CeilAlign(CeilDiv(totalNum, usedCoreNum), BLOCK_ALIGN_ELEM);
        usedCoreNum = CeilDiv(totalNum, blockFactor);

        // UB 切分：输入/输出各 KERNEL_BUFFER_NUM 份双缓冲，单次处理量按 256B 对齐
        int64_t ubBytesPerElem = 2 * KERNEL_BUFFER_NUM * dtypeSize;
        int64_t usableUbSize = static_cast<int64_t>(ubSize);
        usableUbSize = (usableUbSize > UB_RESERVE_BYTES) ? (usableUbSize - UB_RESERVE_BYTES) : usableUbSize;
        ubFactor = FloorAlign(FloorDiv(usableUbSize, ubBytesPerElem), ubAlignElem);
        if (ubFactor < ubAlignElem) {
            ubFactor = ubAlignElem;
        }
    }

    tiling->totalNum = totalNum;
    tiling->blockFactor = blockFactor;
    tiling->ubFactor = ubFactor;

    context->SetBlockDim(static_cast<uint32_t>(usedCoreNum));

    // 根据输入 dtype 选择 tilingKey（勿改）
    uint64_t tilingKey;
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
