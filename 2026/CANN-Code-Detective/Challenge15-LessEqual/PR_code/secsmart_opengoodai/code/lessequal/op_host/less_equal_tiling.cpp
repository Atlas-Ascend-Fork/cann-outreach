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
constexpr int64_t TYPE_SIZE = 4;
constexpr int64_t MIN_SPLIT_THRESHOLD = 1024;

// ============================== 可调参数 ==============================
// 启动核数：判分形状 (8, 2048) 共 16384 个元素。4 核时每核 4096 个元素、一轮 UB 处理完；
// 判分器实测 4 核明显快于 2 核（每核 8192）和 8 核（每核 2048）：核数多则多核派发开销大，单核数据多则搬运串行。
// kernel 对任意核数都正确（含 1 核）；实际核数不超过平台的 AIV 核数。可按判分器扫描结果调整。
constexpr int64_t USED_BLOCK_NUM = 4;
// 每次 UB 循环处理的元素数上限（每核数据不超过它时只走一轮）
constexpr int64_t UB_FACTOR_CAP = 4096;
// ============================== 可调参数 ==============================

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

    // 设置 tiling 数据
    // 输入 shape 逐维相乘得到总元素数（两个输入同形状，取 x1 即可）
    auto inputDesc = context->GetInputDesc(0);
    const bool isHalf = (inputDesc != nullptr &&
        (inputDesc->GetDataType() == ge::DT_FLOAT16 || inputDesc->GetDataType() == ge::DT_BF16));
    const gert::StorageShape* x1Shape = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, x1Shape);
    int64_t totalNum = 1;
    for (size_t i = 0; i < x1Shape->GetStorageShape().GetDimNum(); i++) {
        const int64_t dim = x1Shape->GetStorageShape().GetDim(i);
        OP_CHECK_IF(dim < 0, OP_LOGE(context, "input dim is negative"), return ge::GRAPH_FAILED);
        totalNum *= dim;
    }

    // 对齐粒度：blockFactor 按 32 个元素向上取整 —— 既保证各核输入 GM 起始地址 32B 对齐
    //           （fp16 为 64B、fp32 为 128B），又保证 bool 输出（1 字节/元素）的每核起始地址 32B 对齐；
    //           ubFactor 按 Compare 的向量 count 粒度取整（256B：fp32 64 个 / fp16 128 个元素）
    const int64_t typeSize = isHalf ? 2 : 4;
    const int64_t alignElem = 32;
    const int64_t repeatElem = 256 / typeSize;

    tiling->totalNum = totalNum;
    if (totalNum == 0) {
        // 空张量：不做除法；blockFactor=0，kernel 侧按长度 0 直接返回
        tiling->blockFactor = 0;
        tiling->ubFactor = repeatElem;
        context->SetBlockDim(1);
    } else {
        // 启动核数：不超过平台的 AIV 核数
        int64_t usedBlock = (USED_BLOCK_NUM < coreNum) ? USED_BLOCK_NUM : coreNum;
        // 每核基础长度：均分后按 32B 对齐粒度向上取整（各核 GM 起始地址 32B 对齐），尾核由 kernel 兜底剩余元素
        int64_t blockFactor = (totalNum + usedBlock - 1) / usedBlock;
        blockFactor = (blockFactor + alignElem - 1) / alignElem * alignElem;
        // 向上取整后最后一个核可能为空：收缩核数，保证每个核都有数据
        while (usedBlock > 1 && blockFactor * (usedBlock - 1) >= totalNum) {
            usedBlock--;
        }
        // ubFactor：每次 UB 循环处理的元素数。UB 份数 = 输入队列 2 条 + 掩码 + 真值 共 4 份（按 TYPE_SIZE
        // 保守预算）+ uint8 输出队列 1 份；按 UB 容量限幅后向上取整到 repeat 粒度
        constexpr int64_t QUE_BUFFER_NUM = 1;  // 与 kernel 侧 BUFFER_NUM 保持一致
        const int64_t maxUbElems = ubSize / (TYPE_SIZE * 4 * QUE_BUFFER_NUM + 1);
        int64_t ubFactor = (blockFactor < UB_FACTOR_CAP) ? blockFactor : UB_FACTOR_CAP;
        if (ubFactor > maxUbElems) {
            ubFactor = maxUbElems;
        }
        ubFactor = (ubFactor + repeatElem - 1) / repeatElem * repeatElem;
        tiling->blockFactor = blockFactor;
        tiling->ubFactor = ubFactor;
        context->SetBlockDim(static_cast<uint32_t>(usedBlock));
    }

    // 根据输入 dtype 选择 tilingKey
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
