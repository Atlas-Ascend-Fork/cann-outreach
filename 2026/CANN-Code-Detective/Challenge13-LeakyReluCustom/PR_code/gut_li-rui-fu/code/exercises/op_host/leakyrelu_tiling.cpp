/*!
 * \file leakyrelu_tiling.cpp
 * \brief Leakyrelu 算子 Tiling 实现
 *
 * 切分策略：
 *   1. 多核切分：blockFactor = CeilAlign(CeilDiv(totalNum, coreNum), alignElems)，
 *      usedCoreNum = CeilDiv(totalNum, blockFactor)（<= coreNum）；
 *   2. 核内 UB 切分：ubFactor = min((ubSize - 8KB 预留)/每元素字节数, blockFactor) 再向下按
 *      alignElems 对齐；每元素字节数：fp32 = 4 槽 × 4B；fp16 = 4 槽 × 2B + 2 个 float 计算缓冲
 *      （fp16 提升到 fp32 计算）；固定扣除 8KB 预留（与 kernel UT fixture 的 kUbReserved 一致），
 *      避免把平台上报 UB 全额用尽导致 InitBuffer 越界；
 *   3. dtype 分支：float16 -> TILING_KEY_MODE_0（half kernel），float32 -> TILING_KEY_MODE_1（float kernel）；
 *   4. 契约校验：仅支持 float32/float16，否则返回 GRAPH_FAILED。
 */

#include "register/op_def_registry.h"
#include "op_common/log/log.h"
#include "op_common/op_host/util/math_util.h"
#include "op_common/op_host/util/platform_util.h"
#include "graph/types.h"
#include "../op_kernel/leakyrelu_tiling_data.h"
#include "../op_kernel/leakyrelu_tiling_key.h"

#include <cstring>

namespace optiling {

using Ops::Base::CeilDiv;
using Ops::Base::CeilAlign;
using Ops::Base::FloorAlign;

constexpr uint32_t WS_SYS_SIZE = 0U;
constexpr int64_t UB_BLOCK_SIZE = 32;         // UB 读写最小粒度（字节）
constexpr int64_t QUEUE_SLOTS = 4;            // 输入队列 ×2 + 输出队列 ×2
constexpr int64_t FP16_CALC_BYTES = 8;        // fp16 分支：x/y 两个 float 计算缓冲
constexpr int64_t UB_RESERVED_BYTES = 8192;   // 为框架 UB 池头/对齐预留的安全余量（8KB）
constexpr float DEFAULT_NEGATIVE_SLOPE = 0.01f;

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

static ge::graphStatus LeakyreluTilingFunc(gert::TilingContext* context)
{
    // 1. dtype 契约：仅 float32 / float16（与 OpDef DataType 白名单一致）
    auto inputDesc = context->GetInputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputDesc);
    const ge::DataType dataType = inputDesc->GetDataType();
    OP_CHECK_IF(dataType != ge::DT_FLOAT && dataType != ge::DT_FLOAT16,
                OP_LOGE(context, "Leakyrelu only supports float32/float16, got %d", static_cast<int32_t>(dataType)),
                return ge::GRAPH_FAILED);
    const int64_t dtypeSize = static_cast<int64_t>(ge::GetSizeByDataType(dataType));
    OP_CHECK_IF(dtypeSize <= 0, OP_LOGE(context, "invalid dtype size"), return ge::GRAPH_FAILED);
    const int64_t alignElems = UB_BLOCK_SIZE / dtypeSize;

    // 2. shape 契约：单输入，取 x 的 shape 作为总元素数
    const gert::StorageShape* xShape = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, xShape);
    const int64_t totalNum = xShape->GetStorageShape().GetShapeSize();
    OP_CHECK_IF(totalNum < 0, OP_LOGE(context, "invalid totalNum %ld", totalNum), return ge::GRAPH_FAILED);

    // 3. 平台信息
    uint64_t ubSize = 0U;
    int64_t coreNum = 0;
    OP_CHECK_IF(GetPlatformInfo(context, ubSize, coreNum) != ge::GRAPH_SUCCESS,
                OP_LOGE(context, "GetPlatformInfo error"), return ge::GRAPH_FAILED);
    OP_CHECK_IF(GetWorkspaceSize(context) != ge::GRAPH_SUCCESS,
                OP_LOGE(context, "GetWorkspaceSize error"), return ge::GRAPH_FAILED);

    // 4. 多核切分 + 核内 UB 切分
    int64_t blockFactor = CeilAlign(CeilDiv(totalNum, coreNum), alignElems);
    if (blockFactor <= 0) {
        blockFactor = alignElems;
    }
    int64_t usedCoreNum = CeilDiv(totalNum, blockFactor);
    if (usedCoreNum <= 0) {
        usedCoreNum = 1;
    }
    if (usedCoreNum > coreNum) {
        usedCoreNum = coreNum;
    }
    const int64_t bytesPerElem =
        QUEUE_SLOTS * dtypeSize + ((dataType == ge::DT_FLOAT16) ? FP16_CALC_BYTES : 0);
    // 预留 8KB 后再算 ubFactor 上界；退化平台（ubSize <= 8KB）usableUb 取 0，由 ubFactor<=0 兜底。
    const int64_t rawUbSize = static_cast<int64_t>(ubSize);
    const int64_t usableUb = (rawUbSize > UB_RESERVED_BYTES) ? (rawUbSize - UB_RESERVED_BYTES) : 0;
    int64_t ubFactor = FloorAlign(usableUb / bytesPerElem, alignElems);
    if (ubFactor > blockFactor) {
        ubFactor = blockFactor;
    }
    if (ubFactor <= 0) {
        ubFactor = alignElems;  // 兜底：保证 TilingData 字段为正（真实平台 UB 远大于 8KB，不会命中）
    }

    // 5. 属性 negative_slope（缺省 0.01）
    float negativeSlope = DEFAULT_NEGATIVE_SLOPE;
    auto attrs = context->GetAttrs();
    if (attrs != nullptr) {
        const float* slopePtr = attrs->GetAttrPointer<float>(0);
        if (slopePtr != nullptr) {
            negativeSlope = *slopePtr;
        }
    }

    // 6. 下发 TilingData（先清零，避免结构体填充字节进入 UT 的原始数据比对）
    LeakyreluTilingData* tiling = context->GetTilingData<LeakyreluTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);
    std::memset(reinterpret_cast<void*>(tiling), 0, sizeof(LeakyreluTilingData));
    tiling->totalNum = totalNum;
    tiling->blockFactor = blockFactor;
    tiling->ubFactor = ubFactor;
    tiling->negativeSlope = negativeSlope;

    context->SetBlockDim(static_cast<uint32_t>(usedCoreNum));

    const uint64_t tilingKey = (dataType == ge::DT_FLOAT16) ? GET_TPL_TILING_KEY(LEAKYRELU_TPL_SCH_MODE_0)
                                                           : GET_TPL_TILING_KEY(LEAKYRELU_TPL_SCH_MODE_1);
    context->SetTilingKey(tilingKey);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForLeakyrelu([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

struct LeakyreluCompileInfo {};

IMPL_OP_OPTILING(Leakyrelu).Tiling(LeakyreluTilingFunc).TilingParse<LeakyreluCompileInfo>(TilingParseForLeakyrelu);

} // namespace optiling
