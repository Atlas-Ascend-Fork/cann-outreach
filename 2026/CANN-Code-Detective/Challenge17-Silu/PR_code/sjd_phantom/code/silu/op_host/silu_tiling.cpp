/*!
 * \file silu_tiling.cpp
 * \brief Silu 算子 Tiling 实现
 */

#include "register/op_def_registry.h"
#include "op_common/log/log.h"
#include "op_common/op_host/util/math_util.h"
#include "op_common/op_host/util/platform_util.h"
#include "../op_kernel/silu_tiling_data.h"
#include "../op_kernel/silu_tiling_key.h"

namespace optiling {

using Ops::Base::CeilDiv;
using Ops::Base::CeilAlign;
using Ops::Base::FloorDiv;
using Ops::Base::FloorAlign;
using Ops::Base::GetUbBlockSize;

constexpr uint32_t WS_SYS_SIZE = 0U;
constexpr size_t WORKSPACE_NUM = 1;
constexpr int64_t TYPE_SIZE_FP32 = 4;
constexpr int64_t TYPE_SIZE_FP16 = 2;
// 每个元素占用的 UB 字节数：
//   float32: 输入双缓冲 2*4 + 输出双缓冲 2*4 = 16
//   float16: 输入双缓冲 2*2 + 输出双缓冲 2*2 + 两个 float32 中间缓冲 2*4 = 16
constexpr int64_t UB_BYTES_PER_ELEM = 16;
// UB 预留空间，避免与框架内部使用冲突
constexpr int64_t UB_RESERVED_BYTES = 16 * 1024;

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
    size_t* currentWorkspace = context->GetWorkspaceSizes(WORKSPACE_NUM);
    OP_CHECK_NULL_WITH_CONTEXT(context, currentWorkspace);
    currentWorkspace[0] = WS_SYS_SIZE;
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus SiluTilingFunc(gert::TilingContext* context)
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

    auto inputDesc = context->GetInputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputDesc);
    ge::DataType dataType = inputDesc->GetDataType();
    OP_CHECK_IF(
        dataType != ge::DT_FLOAT && dataType != ge::DT_FLOAT16,
        OP_LOGE(context, "Silu: only support float32/float16, got %d", static_cast<int32_t>(dataType)),
        return ge::GRAPH_FAILED);

    auto inputShapePtr = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputShapePtr);
    int64_t totalNum = EnsureNotScalar(inputShapePtr->GetStorageShape()).GetShapeSize();

    SiluTilingData* tiling = context->GetTilingData<SiluTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);

    const bool isFp16 = (dataType == ge::DT_FLOAT16);
    const int64_t typeSize = isFp16 ? TYPE_SIZE_FP16 : TYPE_SIZE_FP32;
    // 32B 对齐对应的元素个数
    const int64_t blockElem = static_cast<int64_t>(GetUbBlockSize(context)) / typeSize;
    const uint64_t tilingKey = isFp16 ? GET_TPL_TILING_KEY(SILU_TPL_SCH_MODE_0) :
                                        GET_TPL_TILING_KEY(SILU_TPL_SCH_MODE_1);

    tiling->totalNum = totalNum;
    tiling->blockFactor = blockElem;
    tiling->ubFactor = blockElem;

    // 空 Tensor 直接返回，由 kernel 侧空跑
    if (totalNum <= 0) {
        context->SetBlockDim(1);
        context->SetTilingKey(tilingKey);
        return ge::GRAPH_SUCCESS;
    }

    // 多核切分：按 32B 对齐，保证每个核的 GM 起始地址与搬运长度均满足对齐要求
    tiling->blockFactor = CeilAlign(CeilDiv(totalNum, coreNum), blockElem);
    int64_t usedCoreNum = CeilDiv(totalNum, tiling->blockFactor);

    // UB 切分：按可用 UB 大小与每元素占用字节数计算单次循环处理的元素个数
    int64_t availUb = static_cast<int64_t>(ubSize) - UB_RESERVED_BYTES;
    OP_CHECK_IF(
        availUb <= 0, OP_LOGE(context, "Silu: ubSize %lu is too small", ubSize), return ge::GRAPH_FAILED);
    int64_t ubFactor = FloorAlign(FloorDiv(availUb, UB_BYTES_PER_ELEM), blockElem);
    OP_CHECK_IF(ubFactor < blockElem, OP_LOGE(context, "Silu: ubFactor is too small"), return ge::GRAPH_FAILED);
    if (ubFactor > tiling->blockFactor) {
        ubFactor = tiling->blockFactor;
    }
    tiling->ubFactor = ubFactor;

    context->SetBlockDim(static_cast<uint32_t>(usedCoreNum));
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
