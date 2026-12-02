/*!
 * \file addcmul_tiling.cpp
 * \brief Addcmul 算子 Tiling 实现
 */

#include "register/op_def_registry.h"
#include "op_common/log/log.h"
#include "op_common/op_host/util/math_util.h"
#include "op_common/op_host/util/platform_util.h"
#include "../op_kernel/addcmul_tiling_data.h"
#include "../op_kernel/addcmul_tiling_key.h"

namespace optiling {

using Ops::Base::CeilDiv;
using Ops::Base::CeilAlign;
using Ops::Base::FloorDiv;
using Ops::Base::FloorAlign;
using Ops::Base::GetUbBlockSize;

constexpr uint32_t WS_SYS_SIZE = 0U;
constexpr int64_t MIN_SPLIT_THRESHOLD = 1024;
// 各核处理元素数按 32 个元素对齐：float 为 128B、half 为 64B，保证各核 GM 起址 32B 对齐
constexpr int64_t BLOCK_ALIGN_ELEMENTS = 32;
// UB 预算：3 个输入队列 + 1 个输出队列（均双缓冲），half 额外 3 个 float 临时缓冲；
// 统一按每元素 32 字节估算（float: 4*2*4B=32B，half: 4*2*2B+3*4B=28B），并预留 2KB 给同步开销
constexpr int64_t BYTES_PER_ELEMENT = 32;
constexpr int64_t UB_RESERVED_BYTES = 2048;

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

static ge::graphStatus AddcmulTilingFunc(gert::TilingContext* context)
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

    AddcmulTilingData* tiling = context->GetTilingData<AddcmulTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);

    // 逐元素算子，三者输入 shape 一致，按一维展平处理
    const gert::StorageShape* inputShape = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputShape);
    const int64_t totalNum = inputShape->GetStorageShape().GetShapeSize();
    OP_CHECK_IF(totalNum <= 0, OP_LOGE(context, "totalNum must be positive, got %ld", totalNum),
        return ge::GRAPH_FAILED);

    // 读取属性 value（attr 索引 0）
    const auto* attrs = context->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context, attrs);
    const float* valuePtr = attrs->GetAttrPointer<float>(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, valuePtr);
    const float value = *valuePtr;

    // 每核处理元素数：均分后向上对齐，避免尾核越界；实际占用核数按对齐后的 factor 重算
    const int64_t blockFactor = CeilAlign(CeilDiv(totalNum, coreNum), BLOCK_ALIGN_ELEMENTS);
    const int64_t usedCores = CeilDiv(totalNum, blockFactor);

    // 单次 UB 循环元素数：不超过每核数据量，且受 UB 预算限制，按 32 元素对齐
    const int64_t usableUbBytes = static_cast<int64_t>(ubSize) - UB_RESERVED_BYTES;
    OP_CHECK_IF(usableUbBytes < static_cast<int64_t>(BYTES_PER_ELEMENT * BLOCK_ALIGN_ELEMENTS),
        OP_LOGE(context, "ubSize is too small, ubSize=%lu", ubSize),
        return ge::GRAPH_FAILED);
    const int64_t ubBudget = FloorAlign(FloorDiv(usableUbBytes, BYTES_PER_ELEMENT), BLOCK_ALIGN_ELEMENTS);
    const int64_t ubFactor = (blockFactor < ubBudget) ? blockFactor : ubBudget;

    tiling->totalNum = totalNum;
    tiling->blockFactor = blockFactor;
    tiling->ubFactor = ubFactor;
    tiling->value = value;
    tiling->reserved = 0;

    context->SetBlockDim(static_cast<uint32_t>(usedCores));

    // 根据输入 dtype 选择 tilingKey：0 -> half，1 -> float
    uint64_t tilingKey;
    auto inputDesc = context->GetInputDesc(0);
    if (inputDesc != nullptr && (inputDesc->GetDataType() == ge::DT_FLOAT16 || inputDesc->GetDataType() == ge::DT_BF16)) {
        tilingKey = GET_TPL_TILING_KEY(ADDCMUL_TPL_SCH_MODE_0);
    } else {
        tilingKey = GET_TPL_TILING_KEY(ADDCMUL_TPL_SCH_MODE_1);
    }
    context->SetTilingKey(tilingKey);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForAddcmul([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

struct AddcmulCompileInfo {};

IMPL_OP_OPTILING(Addcmul).Tiling(AddcmulTilingFunc).TilingParse<AddcmulCompileInfo>(TilingParseForAddcmul);

} // namespace optiling
