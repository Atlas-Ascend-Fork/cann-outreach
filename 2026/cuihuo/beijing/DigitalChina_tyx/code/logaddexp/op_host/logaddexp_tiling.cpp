/*!
 * \file logaddexp_tiling.cpp
 * \brief Logaddexp 算子 Tiling 实现（参考 relu tiling 范式）
 */

#include "register/op_def_registry.h"
#include "op_common/log/log.h"
#include "op_common/op_host/util/math_util.h"
#include "op_common/op_host/util/platform_util.h"
#include "../op_kernel/logaddexp_tiling_data.h"
#include "../op_kernel/logaddexp_tiling_key.h"

namespace optiling {

using Ops::Base::CeilDiv;
using Ops::Base::CeilAlign;
using Ops::Base::FloorDiv;
using Ops::Base::FloorAlign;
using Ops::Base::GetUbBlockSize;

constexpr uint32_t WS_SYS_SIZE = 0U;
// 每 tile 元素数为 UB_ALIGN_ELEMS 的整数倍，保证 UB 缓冲区 32B 对齐
constexpr int64_t UB_ALIGN_ELEMS = 256;
// 为 TPipe/系统预留的 UB 空间
constexpr uint64_t UB_RESERVED_SIZE = 8192U;
// kernel 侧 TQue 深度：x / y / z 各双缓冲 + 1 块临时 Tensor
constexpr int64_t BUFFER_NUM = 2;
constexpr int64_t BUF_FACTOR = 3 * BUFFER_NUM + 1;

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

static ge::graphStatus LogaddexpTilingFunc(gert::TilingContext* context)
{
    // 阶段1：平台信息（UB 大小、AIV 核数）
    uint64_t ubSize;
    int64_t coreNum;
    OP_CHECK_IF(
        GetPlatformInfo(context, ubSize, coreNum) != ge::GRAPH_SUCCESS,
        OP_LOGE(context, "GetPlatformInfo error"),
        return ge::GRAPH_FAILED);

    // 阶段2：workspace（本算子纯逐元素搬运，无需额外 workspace）
    OP_CHECK_IF(
        GetWorkspaceSize(context) != ge::GRAPH_SUCCESS,
        OP_LOGE(context, "GetWorkspaceSize error"),
        return ge::GRAPH_FAILED);

    LogaddexpTilingData* tiling = context->GetTilingData<LogaddexpTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);

    const gert::StorageShape* inputShape = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputShape);
    const gert::CompileTimeTensorDesc* inputDesc = context->GetInputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputDesc);

    // 阶段3：按 dtype 生成 tilingKey（fp16/bf16 -> schMode 0，fp32 -> schMode 1）
    ge::DataType dtype = inputDesc->GetDataType();
    int64_t typeSize = 4;
    uint64_t tilingKey = 0;
    if (dtype == ge::DT_FLOAT16 || dtype == ge::DT_BF16) {
        typeSize = 2;
        tilingKey = GET_TPL_TILING_KEY(LOGADDEXP_TPL_SCH_MODE_0);
    } else {
        tilingKey = GET_TPL_TILING_KEY(LOGADDEXP_TPL_SCH_MODE_1);
    }
    context->SetTilingKey(tilingKey);

    // 阶段4：由 shape 计算总元素数（按线性展开，不做广播）
    int64_t totalNum = 1;
    const gert::Shape& storageShape = inputShape->GetStorageShape();
    size_t dimNum = storageShape.GetDimNum();
    for (size_t i = 0; i < dimNum; ++i) {
        int64_t dim = storageShape.GetDim(i);
        OP_CHECK_IF(dim < 0, OP_LOGE(context, "dynamic shape is not supported"), return ge::GRAPH_FAILED);
        totalNum *= dim;
    }
    if (totalNum < 0) {
        totalNum = 0;
    }

    // 阶段5：UB 切分。每元素占用 (3 * BUFFER_NUM + 1) 份 UB 空间
    uint64_t usableUbSize = (ubSize > UB_RESERVED_SIZE) ? (ubSize - UB_RESERVED_SIZE) : (ubSize / 2);
    int64_t ubMax = FloorAlign(static_cast<int64_t>(usableUbSize / BUF_FACTOR / typeSize), UB_ALIGN_ELEMS);
    if (ubMax < UB_ALIGN_ELEMS) {
        ubMax = UB_ALIGN_ELEMS;
    }

    // 阶段6：多核切分。默认按 32B 对齐走 DataCopy 快路径；
    // 单核元素数足够多时按 4KB（1024 个 fp32）对齐，实测大 shape 带宽提升约 1%
    int64_t alignElems = static_cast<int64_t>(GetUbBlockSize(context)) / typeSize;
    if (totalNum > 0 && CeilDiv(totalNum, coreNum) >= 4096) {
        alignElems = 1024;
    }
    int64_t blockFactor = 0;
    int64_t ubFactor = ubMax;
    int64_t usedCoreNum = 1;
    if (totalNum > 0) {
        usedCoreNum = (totalNum < coreNum) ? totalNum : coreNum;
        blockFactor = CeilAlign(CeilDiv(totalNum, usedCoreNum), alignElems);
        usedCoreNum = CeilDiv(totalNum, blockFactor);
        // 小 shape 时按单核实际元素数裁小 tile，避免申请远大于需求的 UB
        if (blockFactor < ubMax) {
            ubFactor = CeilAlign(blockFactor, UB_ALIGN_ELEMS);
            if (ubFactor > ubMax) {
                ubFactor = ubMax;
            }
        }
    }

    tiling->totalNum = totalNum;
    tiling->blockFactor = blockFactor;
    tiling->ubFactor = ubFactor;
    context->SetBlockDim(static_cast<uint32_t>(usedCoreNum));
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForLogaddexp([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

struct LogaddexpCompileInfo {};

IMPL_OP_OPTILING(Logaddexp).Tiling(LogaddexpTilingFunc).TilingParse<LogaddexpCompileInfo>(TilingParseForLogaddexp);

} // namespace optiling