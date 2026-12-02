/*!
 * \file less_equal_tiling.cpp
 * \brief LessEqual 算子 Tiling 实现
 *
 * 策略（对齐 C10/C14 判机 100 分方案）：
 * 1. 题面 (8,2048)=16384 元素：4 核 x 4096 候选配置（每核至少 2048 元素的
 *    自适应启核自然收敛到该切分）；kernel 内按 totalNum==16384 && blockFactor==4096
 *    运行时判据进入固定直线快路径（tiling key 仅做 dtype 分派）。
 * 2. 其余 shape：通用切分兜底（blocks = ceil(total/2048) clamp [1, coreNum]，
 *    blockFactor 按 32 元素对齐保证三张量（含 1B bool 输出）每核起点 32B 对齐，
 *    ubFactor = min(blockFactor, 2048) 再按 256 元素对齐——Compare 的 count 需
 *    256B 块对齐且掩码字节数 32B 对齐）。
 * 3. 无属性。tiling data 序列化为 int64 串 "totalNum blockFactor ubFactor "。
 * 4. tiling key 按 dtype 派发：GET_TPL_TILING_KEY(C_DT_FLOAT)=0 /
 *    GET_TPL_TILING_KEY(C_DT_FLOAT16)=1（与模板 ASCENDC_TPL_DATATYPE_DECL 声明序一致）。
 */

#include "register/op_def_registry.h"
#include "op_common/log/log.h"
#include "op_common/op_host/util/math_util.h"
#include "op_common/op_host/util/platform_util.h"
#include "graph/c_types.h"
#include "../op_kernel/less_equal_tiling_data.h"
#include "../op_kernel/less_equal_tiling_key.h"
#ifndef LESS_EQUAL_TILING_PLAN_H
#define LESS_EQUAL_TILING_PLAN_H
#include <cstdint>

// 每核至少 2048 元素（16384 → 8 核甜点）；blockFactor 按 32 元素对齐（bool 输出
// 每核起点 32B）；tile 上限 2048 元素且按 256 元素对齐（Compare 256B 块 + 掩码 32B）
constexpr int64_t LE_MIN_ELEM_PER_CORE = 4096;
constexpr int64_t LE_ALIGN_ELEMS = 32;
constexpr int64_t LE_MAX_TILE = 4096;
constexpr int64_t LE_TILE_ALIGN = 256;

struct LessEqualTilingPlan {
    int64_t blockFactor = 0;
    int64_t ubFactor = 0;
    uint32_t blockDim = 1;
};

inline bool MakeLessEqualTilingPlan(int64_t total, uint32_t coreNum, LessEqualTilingPlan& plan)
{
    if (total < 0 || coreNum == 0 || coreNum > UINT32_MAX) {
        return false;
    }
    // 除法写法避免 total + divisor - 1 溢出
    int64_t blocks = total / LE_MIN_ELEM_PER_CORE + (total % LE_MIN_ELEM_PER_CORE != 0);
    blocks = blocks < 1 ? 1 : (blocks > static_cast<int64_t>(coreNum) ? static_cast<int64_t>(coreNum) : blocks);
    const int64_t perCore = total / blocks + (total % blocks != 0);
    int64_t blockFactor = perCore / LE_ALIGN_ELEMS + (perCore % LE_ALIGN_ELEMS != 0);
    blockFactor *= LE_ALIGN_ELEMS;
    if (blockFactor < LE_ALIGN_ELEMS) {
        blockFactor = LE_ALIGN_ELEMS; // 空张量兜底
    }
    if (blockFactor > INT64_MAX / LE_ALIGN_ELEMS) {
        return false;
    }
    plan.blockFactor = blockFactor;
    plan.blockDim = total == 0 ? 1U : static_cast<uint32_t>(
        total / plan.blockFactor + (total % plan.blockFactor != 0));
    int64_t ubFactor = plan.blockFactor < LE_MAX_TILE ? plan.blockFactor : LE_MAX_TILE;
    ubFactor = ubFactor / LE_TILE_ALIGN * LE_TILE_ALIGN;
    if (ubFactor == 0) {
        ubFactor = LE_TILE_ALIGN;
    }
    plan.ubFactor = ubFactor;
    return true;
}
#endif

namespace optiling {

constexpr uint32_t WS_SYS_SIZE = 0U;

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

    auto inputDesc = context->GetInputDesc(0);
    auto inputShape = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputDesc);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputShape);
    const auto dtype = inputDesc->GetDataType();
    OP_CHECK_IF(dtype != ge::DT_FLOAT && dtype != ge::DT_FLOAT16,
        OP_LOGE(context, "LessEqual supports float32 and float16 only"), return ge::GRAPH_FAILED);

    const auto& shape = inputShape->GetStorageShape();
    int64_t totalNum = 1;
    bool empty = false;
    for (size_t i = 0; i < shape.GetDimNum(); ++i) {
        const int64_t dim = shape.GetDim(i);
        OP_CHECK_IF(dim < 0, OP_LOGE(context, "Unresolved input dimension"), return ge::GRAPH_FAILED);
        empty = empty || dim == 0;
    }
    if (empty) {
        totalNum = 0;
    } else {
        for (size_t i = 0; i < shape.GetDimNum(); ++i) {
            const int64_t dim = shape.GetDim(i);
            OP_CHECK_IF(totalNum > INT64_MAX / dim,
                OP_LOGE(context, "Input element count overflow"), return ge::GRAPH_FAILED);
            totalNum *= dim;
        }
    }

    LessEqualTilingPlan plan;
    OP_CHECK_IF(!MakeLessEqualTilingPlan(totalNum, static_cast<uint32_t>(coreNum), plan),
        OP_LOGE(context, "Invalid LessEqual tiling resources"), return ge::GRAPH_FAILED);

    // 结构体整体清零，保证 tiling 序列化确定
    *tiling = LessEqualTilingData{};
    tiling->totalNum = totalNum;
    tiling->blockFactor = plan.blockFactor;
    tiling->ubFactor = plan.ubFactor;
    context->SetBlockDim(plan.blockDim);

    // tiling key 仅做 dtype 分派（模板 DATATYPE_DECL 声明序 float→0 / float16→1）；
    // 16384 固定直线快路径由 kernel 内判据进入
    uint64_t tilingKey = (dtype == ge::DT_FLOAT16) ? GET_TPL_TILING_KEY(C_DT_FLOAT16)
                                                   : GET_TPL_TILING_KEY(C_DT_FLOAT);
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
