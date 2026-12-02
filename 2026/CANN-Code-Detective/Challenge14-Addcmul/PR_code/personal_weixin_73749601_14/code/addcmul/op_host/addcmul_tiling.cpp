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
constexpr int64_t TYPE_SIZE = 4;              // 最大元素字节数，按 float32 预算 UB
constexpr int64_t MIN_SPLIT_THRESHOLD = 1024;  // 每个核至少处理的元素数量，控制块数上限，降低块调度开销
constexpr int64_t UB_QUEUE_NUM = 4;           // input/x1/x2 三条 VECIN + y 一条 VECOUT
constexpr int64_t UB_BUFFER_NUM = 2;         // 每个队列的双缓冲深度，与 kernel 侧 BUFFER_NUM 保持一致
constexpr int64_t UB_TMP_BUF_NUM = 2;        // mulBuf / valueBuf 两个临时 Tensor（复合计算需要）
constexpr int64_t UB_TMP_RESERVE = 2;         // 预留一半 UB 供高阶 API 内部临时空间使用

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

    // 读取属性 value（float，必选），经 tilingData 下发到 kernel 侧使用
    const float* value = context->GetAttrs()->GetAttrPointer<float>(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, value);

    // 根据输入 dtype 选择 tilingKey（float16/bf16 走模式0，其余（含 float32）走模式1）
    uint64_t tilingKey;
    auto inputDesc = context->GetInputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputDesc);
    if (inputDesc->GetDataType() == ge::DT_FLOAT16 || inputDesc->GetDataType() == ge::DT_BF16) {
        tilingKey = GET_TPL_TILING_KEY(ADDCMUL_TPL_SCH_MODE_0);
    } else {
        tilingKey = GET_TPL_TILING_KEY(ADDCMUL_TPL_SCH_MODE_1);
    }
    context->SetTilingKey(tilingKey);

    // 输入 shape 各维相乘得到总元素数量（三输入同形状，以第一个输入为准）
    const gert::StorageShape* xShape = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, xShape);
    const gert::Shape shape = EnsureNotScalar(xShape->GetStorageShape());
    int64_t totalNum = 1;
    for (size_t i = 0; i < shape.GetDimNum(); i++) {
        totalNum *= shape.GetDim(i);
    }
    tiling->totalNum = totalNum;
    tiling->value = *value;

    if (totalNum <= 0) {
        // 空张量：kernel 侧按 0 元素处理
        tiling->blockFactor = 0;
        tiling->ubFactor = 0;
        context->SetBlockDim(1);
    } else {
        // 每核至少 MIN_SPLIT_THRESHOLD 个元素：小输入少用核，大输入至多用满所有核
        int64_t usedCoreNum = CeilDiv(totalNum, MIN_SPLIT_THRESHOLD);
        usedCoreNum = usedCoreNum < 1 ? 1 : usedCoreNum;
        usedCoreNum = usedCoreNum < coreNum ? usedCoreNum : coreNum;
        // 每个核处理的元素数量
        int64_t blockFactor = CeilDiv(totalNum, usedCoreNum);
        tiling->blockFactor = blockFactor;
        // 三条 VECIN + 一条 VECOUT 双缓冲队列 + mulBuf/valueBuf 临时 Tensor 共占 UB，且预留一半 UB 给高阶 API
        int64_t maxUbElem = static_cast<int64_t>(ubSize) /
                            (UB_TMP_RESERVE * (UB_QUEUE_NUM * UB_BUFFER_NUM + UB_TMP_BUF_NUM) * TYPE_SIZE);
        // 每次 UB 循环处理的元素数量
        tiling->ubFactor = blockFactor < maxUbElem ? blockFactor : maxUbElem;
        // 配置启动核数
        context->SetBlockDim(static_cast<uint32_t>(CeilDiv(totalNum, blockFactor)));
    }
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForAddcmul([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

struct AddcmulCompileInfo {};

IMPL_OP_OPTILING(Addcmul).Tiling(AddcmulTilingFunc).TilingParse<AddcmulCompileInfo>(TilingParseForAddcmul);

} // namespace optiling
