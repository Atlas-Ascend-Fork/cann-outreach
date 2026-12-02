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
using Ops::Base::FloorDiv;
using Ops::Base::FloorAlign;
using Ops::Base::GetUbBlockSize;

constexpr uint32_t WS_SYS_SIZE = 0U;
constexpr int64_t MIN_SPLIT_THRESHOLD = 1024;
// UB 缓冲块数：2 条 VECIN + 1 条 VECOUT（各双缓冲）+ 4 块 VECCALC 临时（掩码/真值/假值/Select 输出），并预留余量
constexpr int64_t UB_BUFFER_COUNT = 12;
// Compare/Select 需按完整 repeat 计算：fp32 每 repeat 64 个、fp16 每 repeat 128 个，
// ubFactor 与 blockFactor 分别按 128/32 元素对齐，保证整 repeat 与 GM 起始对齐
constexpr int64_t UB_ALIGN_ELEMENT = 128;
constexpr int64_t GM_ALIGN_ELEMENT = 32;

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

    // 1. 输入 shape 逐维相乘得到总元素数（两个输入同形状，取 x1 即可）
    auto x1Shape = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, x1Shape);
    const gert::Shape& shape = EnsureNotScalar(x1Shape->GetStorageShape());
    int64_t totalNum = 1;
    for (size_t i = 0; i < shape.GetDimNum(); i++) {
        totalNum *= shape.GetDim(i);
    }
    tiling->totalNum = totalNum;

    // 2. 多核切分：每核至少处理 MIN_SPLIT_THRESHOLD 个元素，且不超过 AIV 核数
    if (coreNum <= 0) {
        coreNum = 1;
    }
    int64_t blockDim = CeilDiv(totalNum, MIN_SPLIT_THRESHOLD);
    if (blockDim > coreNum) {
        blockDim = coreNum;
    }
    if (blockDim < 1) {
        blockDim = 1;
    }

    // 3. 每核元素数：向上按 32B 对齐（GetUbBlockSize/typeSize），保证各核 GM 起始地址对齐
    auto inputDesc = context->GetInputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputDesc);
    const bool isHalf = (inputDesc->GetDataType() == ge::DT_FLOAT16 || inputDesc->GetDataType() == ge::DT_BF16);
    const int64_t typeSize = isHalf ? 2 : 4;
    const int64_t alignElems = static_cast<int64_t>(GetUbBlockSize(context)) / typeSize;
    int64_t blockFactor = CeilAlign(CeilDiv(totalNum, blockDim), alignElems);
    if (blockFactor < 1) {
        blockFactor = 1;
    }
    tiling->blockFactor = blockFactor;

    // 4. UB 每轮元素数：受 UB 容量限制（队列 × 双缓冲 + 临时），向下按 128 元素对齐
    //    （Compare/Select 需按完整 repeat 计算），并钳制到不超过 blockFactor
    int64_t ubQuota = static_cast<int64_t>(ubSize) / (UB_BUFFER_COUNT * typeSize);
    int64_t ubFactor = ubQuota < blockFactor ? ubQuota : blockFactor;
    // 先钳制到 blockFactor，再向下按 128 元素对齐，保证 Compare/Select 的整 repeat 契约
    if (ubFactor > blockFactor) {
        ubFactor = blockFactor;
    }
    ubFactor = FloorAlign(ubFactor, UB_ALIGN_ELEMENT);
    if (ubFactor < UB_ALIGN_ELEMENT) {
        // 每核数据不足一个对齐粒度（blockFactor < 128，如 totalNum=100 的小 shape）：
        // 显式承认 ubFactor 非整 repeat，kernel 侧按 calcNum 上取整到完整 repeat 计算、
        // 仅拷出有效元素数（Init 已保证缓冲按对齐后长度分配），不会越界
        ubFactor = blockFactor;
    }
    tiling->ubFactor = ubFactor;

    // 5. 配置启动核数
    context->SetBlockDim(static_cast<uint32_t>(blockDim));

    // 6. 根据输入 dtype 选择 tilingKey（float16/bf16 -> MODE_0，float -> MODE_1）
    uint64_t tilingKey;
    if (isHalf) {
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
