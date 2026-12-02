/*!
 * \file sqrt_tiling.cpp
 * \brief Sqrt 算子 Tiling 实现
 */

#include "register/op_def_registry.h"
#include "op_common/log/log.h"
#include "op_common/op_host/util/math_util.h"
#include "op_common/op_host/util/platform_util.h"
#include "../op_kernel/sqrt_tiling_data.h"
#include "../op_kernel/sqrt_tiling_key.h"

namespace optiling {

using Ops::Base::CeilDiv;
using Ops::Base::CeilAlign;
using Ops::Base::FloorDiv;
using Ops::Base::FloorAlign;
using Ops::Base::GetUbBlockSize;

constexpr uint32_t WS_SYS_SIZE = 0U;
constexpr int64_t TYPE_SIZE = 4;
constexpr int64_t MIN_SPLIT_THRESHOLD = 1024;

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

static ge::graphStatus SqrtTilingFunc(gert::TilingContext* context)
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

    SqrtTilingData* tiling = context->GetTilingData<SqrtTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);

    // 输入 shape 逐维相乘得到总元素数
    const gert::StorageShape* xShape = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, xShape);
    int64_t totalNum = 1;
    for (size_t i = 0; i < xShape->GetStorageShape().GetDimNum(); i++) {
        totalNum *= xShape->GetStorageShape().GetDim(i);
    }

    OP_CHECK_IF(
        totalNum <= 0,
        OP_LOGE(context, "totalNum is 0, empty tensor"),
        return ge::GRAPH_FAILED);

    // 动态核数：小数据单核（多核调度开销占优），大数据多核并行
    // （11 期测试点含大 shape：单核 67-136μs vs 最优 11-14μs，多核是大数据的必经之路）
    // 分级核数：小块 16 核（20 核切太碎反而慢），大块 20 核（v4/v5 平台实测）
    int64_t usedCore = 1;
    if (totalNum >= 1) {
        usedCore = (totalNum < 32768) ? 16 : 20;
        if (usedCore > coreNum) {
            usedCore = coreNum;
        }
    }
    // 对齐单位按字节计算并随 dtype 变化：fp32 为 8 元素/32B，fp16、bf16 为 16 元素/32B。
    // 只按 8 元素对齐时，fp16 的奇数核 GM 起始地址只有 16B 对齐，不满足 DataCopy 要求。
    auto inputDesc0 = context->GetInputDesc(0);
    int64_t typeSize = TYPE_SIZE;
    if (inputDesc0 != nullptr && (inputDesc0->GetDataType() == ge::DT_FLOAT16 ||
                                  inputDesc0->GetDataType() == ge::DT_BF16)) {
        typeSize = 2;
    }
    constexpr int64_t ALIGN_BYTES = 32;
    const int64_t alignEle = ALIGN_BYTES / typeSize;

    int64_t blockFactor = totalNum / usedCore;
    blockFactor = blockFactor / alignEle * alignEle;  // 保证每核 GM 起始地址 32B 对齐
    if (blockFactor <= 0) {
        blockFactor = totalNum;
        usedCore = 1;
    }

    // ubFactor 为每次 UB 搬运/计算的元素数：
    // Sqrt 简单接口无临时缓冲，UB 内存份数 = 2 队列 × BUFFER_NUM
    // fp16 元素 2B：TYPE_SIZE 按 dtype 取半，ubFactor 相应翻倍，减少循环轮数
    constexpr int64_t QUE_BUFFER_NUM = 2;  // 与 kernel 侧 BUFFER_NUM 保持一致
    constexpr int64_t TMP_TENSOR_NUM = 0;  // Sqrt(dst, src, count) 无额外临时张量
    int64_t maxUbElems = ubSize / (typeSize * (2 * QUE_BUFFER_NUM + TMP_TENSOR_NUM));
    int64_t ubFactor = (blockFactor < maxUbElems) ? blockFactor : maxUbElems;
    ubFactor = ubFactor / alignEle * alignEle;  // 保证 UB 内偏移 32B 对齐
    if (ubFactor <= 0) {
        ubFactor = alignEle;
    }

    tiling->totalNum = totalNum;
    tiling->blockFactor = blockFactor;
    tiling->ubFactor = ubFactor;

    context->SetBlockDim(static_cast<uint32_t>(usedCore));  // 动态核数：小数据 1 核，大数据多核

    // 根据输入 dtype 选择 tilingKey
    uint64_t tilingKey;
    auto inputDesc = inputDesc0;
    if (inputDesc != nullptr && (inputDesc->GetDataType() == ge::DT_FLOAT16 || inputDesc->GetDataType() == ge::DT_BF16)) {
        tilingKey = GET_TPL_TILING_KEY(SQRT_TPL_SCH_MODE_0);
    } else {
        tilingKey = GET_TPL_TILING_KEY(SQRT_TPL_SCH_MODE_1);
    }
    context->SetTilingKey(tilingKey);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForSqrt([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

struct SqrtCompileInfo {};

IMPL_OP_OPTILING(Sqrt).Tiling(SqrtTilingFunc).TilingParse<SqrtCompileInfo>(TilingParseForSqrt);

} // namespace optiling
