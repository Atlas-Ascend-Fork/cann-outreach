/*!
 * \file silu_tiling.cpp
 * \brief Silu 算子 Tiling 实现
 *
 * UB 预算（ubFactor 个元素）：
 *   in  queue : 2 * ubFactor * sizeof(T)
 *   out queue : 2 * ubFactor * sizeof(T)
 *   fp32 中间 : fp32 路径 1 个，fp16 路径 3 个
 * 即 perElem = 4 * sizeof(T) + (sizeof(T)==4 ? 4 : 12)，两种 dtype 都是 20 B/elem，
 * 再取 UB 的 75% 作为上限。
 */

#include <algorithm>
#include <limits>
#include "register/op_def_registry.h"
#include "op_common/log/log.h"
#include "op_common/op_host/util/math_util.h"
#include "op_common/op_host/util/platform_util.h"
#include "../op_kernel/silu_tiling_data.h"
#include "../op_kernel/silu_tiling_key.h"

namespace optiling {

using Ops::Base::CeilDiv;
using Ops::Base::CeilAlign;
using Ops::Base::FloorAlign;

constexpr uint32_t WS_SYS_SIZE = 0U;
constexpr int64_t UB_SAFE_RATIO_NUM = 3;
constexpr int64_t UB_SAFE_RATIO_DEN = 4;
constexpr int64_t MIN_UB_FACTOR = 64;
constexpr int64_t MAX_UB_FACTOR = 16384;
constexpr int64_t BUFFER_NUM_ELEMS_PAD = 64;  // 与 kernel 的 PAD_ELEMS 一致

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

static ge::graphStatus SiluTilingFunc(gert::TilingContext* context)
{
    uint64_t ubSize = 0;
    int64_t coreNum = 0;
    OP_CHECK_IF(
        GetPlatformInfo(context, ubSize, coreNum) != ge::GRAPH_SUCCESS,
        OP_LOGE(context, "GetPlatformInfo error"),
        return ge::GRAPH_FAILED);

    OP_CHECK_IF(
        GetWorkspaceSize(context) != ge::GRAPH_SUCCESS,
        OP_LOGE(context, "GetWorkspaceSize error"),
        return ge::GRAPH_FAILED);

    const gert::StorageShape* inputStorageShape = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputStorageShape);
    const gert::Shape& inputShape = inputStorageShape->GetStorageShape();

    // 逐维累乘求 totalNum。SiluTilingData 的三个字段均为 int64_t，
    // 这里额外校验维度非负与乘积不溢出 int64，避免异常 shape 静默回绕。
    int64_t totalNum = 1;
    const size_t dimNum = inputShape.GetDimNum();
    for (size_t i = 0; i < dimNum; ++i) {
        const int64_t dim = inputShape.GetDim(i);
        OP_CHECK_IF(
            dim < 0,
            OP_LOGE(context, "invalid dim %lld at axis %zu", static_cast<long long>(dim), i),
            return ge::GRAPH_FAILED);
        OP_CHECK_IF(
            dim != 0 && totalNum > std::numeric_limits<int64_t>::max() / dim,
            OP_LOGE(context, "shape product overflow at axis %zu", i),
            return ge::GRAPH_FAILED);
        totalNum *= dim;
    }

    auto inputDesc = context->GetInputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputDesc);
    const ge::DataType dtype = inputDesc->GetDataType();
    OP_CHECK_IF(
        dtype != ge::DT_FLOAT && dtype != ge::DT_FLOAT16,
        OP_LOGE(context, "unsupported dtype %d", static_cast<int32_t>(dtype)),
        return ge::GRAPH_FAILED);

    const int64_t typeSize = (dtype == ge::DT_FLOAT) ? 4 : 2;
    const int64_t alignElems = 32 / typeSize;  // 32B 对齐的元素数

    SiluTilingData* tiling = context->GetTilingData<SiluTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);

    tiling->totalNum = totalNum;

    if (totalNum <= 0) {
        tiling->blockFactor = 0;
        tiling->ubFactor = MIN_UB_FACTOR;
        context->SetBlockDim(1);
    } else {
        // 每个核的连续元素数：先按核均分，再按 32B 对齐，保证 GM 起始地址对齐
        int64_t blockFactor = CeilDiv(totalNum, coreNum);
        blockFactor = CeilAlign(blockFactor, alignElems);
        blockFactor = std::max<int64_t>(blockFactor, alignElems);

        // UB 上限：2 个输入 + 2 个输出 T 缓冲 + fp32 中间缓冲
        //   fp32 路径：fp32D 一个（x 直接参与 Div）           -> 4 B/elem
        //   fp16 路径：fp32X / fp32D / fp32Y 三个             -> 12 B/elem
        const int64_t perElem = 4 * typeSize + ((typeSize == 4) ? 4 : 12);
        const int64_t ubBytes = static_cast<int64_t>(ubSize) * UB_SAFE_RATIO_NUM / UB_SAFE_RATIO_DEN;
        int64_t ubFactor = FloorAlign(ubBytes / perElem, static_cast<int64_t>(64));
        ubFactor = std::max<int64_t>(ubFactor, MIN_UB_FACTOR);
        ubFactor = std::min<int64_t>(ubFactor, MAX_UB_FACTOR);
        // 守护：kernel 每个 buffer 多分配 PAD_ELEMS 个元素，clamp 之后仍必须放得进真实 UB
        OP_CHECK_IF(
            (ubFactor + BUFFER_NUM_ELEMS_PAD) * perElem > static_cast<int64_t>(ubSize),
            OP_LOGE(context, "ubFactor %lld does not fit UB %llu",
                    static_cast<long long>(ubFactor), static_cast<unsigned long long>(ubSize)),
            return ge::GRAPH_FAILED);

        tiling->blockFactor = blockFactor;
        tiling->ubFactor = ubFactor;
        context->SetBlockDim(coreNum);
    }

    // 根据输入 dtype 选择 tilingKey（白名单已在上面校验，这里显式分支便于阅读）
    uint64_t tilingKey;
    if (dtype == ge::DT_FLOAT) {
        tilingKey = GET_TPL_TILING_KEY(SILU_TPL_SCH_MODE_1);
    } else if (dtype == ge::DT_FLOAT16) {
        tilingKey = GET_TPL_TILING_KEY(SILU_TPL_SCH_MODE_0);
    } else {
        OP_LOGE(context, "unreachable dtype %d", static_cast<int32_t>(dtype));
        return ge::GRAPH_FAILED;
    }
    context->SetTilingKey(tilingKey);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForSilu([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

struct SiluCompileInfo {};

IMPL_OP_OPTILING(Silu).Tiling(SiluTilingFunc).TilingParse<SiluCompileInfo>(TilingParseForSilu);

} // namespace optiling
