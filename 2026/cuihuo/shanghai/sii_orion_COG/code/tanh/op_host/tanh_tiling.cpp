/*!
 * \file tanh_tiling.cpp
 * \brief Tanh 算子 Tiling 实现
 */

#include "register/op_def_registry.h"
#include "op_common/log/log.h"
#include "op_common/op_host/util/math_util.h"
#include "op_common/op_host/util/platform_util.h"
#include "../op_kernel/tanh_tiling_data.h"
#include "../op_kernel/tanh_tiling_key.h"

namespace optiling {

using Ops::Base::CeilDiv;
using Ops::Base::CeilAlign;
using Ops::Base::FloorDiv;
using Ops::Base::FloorAlign;
using Ops::Base::GetUbBlockSize;

constexpr uint32_t WS_SYS_SIZE = 0U;
constexpr int64_t FP32_SIZE = 4;
constexpr int64_t FP16_SIZE = 2;
// 输入/输出队列各 2 块（double buffer），共 4 份元素空间
constexpr int64_t QUEUE_DATA_NUM = 4;
// 小 shape 降核：每核至少 4KB 数据，避免满核时每核只有几百个元素。
// 16K 元素是实测拐点：不超过 16K 时降核收益明显，超过后满核更优。
constexpr int64_t SMALL_SHAPE_ELEMS = 16384;
constexpr int64_t MIN_BYTES_PER_CORE = 4096;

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

static ge::graphStatus TanhTilingFunc(gert::TilingContext* context)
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

    TanhTilingData* tiling = context->GetTilingData<TanhTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);

    auto inputShape = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputShape);
    auto inputDesc = context->GetInputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputDesc);

    const int64_t totalNum = inputShape->GetStorageShape().GetShapeSize();
    const ge::DataType dataType = inputDesc->GetDataType();
    const int64_t typeSize = (dataType == ge::DT_FLOAT16 || dataType == ge::DT_BF16) ? FP16_SIZE : FP32_SIZE;
    const int64_t blockAlign = static_cast<int64_t>(GetUbBlockSize(context)) / typeSize;

    // 按核切分：不超过 SMALL_SHAPE_ELEMS 的小 shape 主动降核，
    // 保证每核至少 MIN_BYTES_PER_CORE 字节；更大的 shape 用满 coreNum。
    int64_t blockFactor = 1;
    int64_t usedCoreNum = 1;
    if (totalNum > 0) {
        if (totalNum <= SMALL_SHAPE_ELEMS) {
            usedCoreNum = CeilDiv(totalNum * typeSize, MIN_BYTES_PER_CORE);
            if (usedCoreNum > coreNum) {
                usedCoreNum = coreNum;
            }
        } else {
            usedCoreNum = coreNum;
        }
        blockFactor = CeilAlign(CeilDiv(totalNum, usedCoreNum), blockAlign);
        usedCoreNum = CeilDiv(totalNum, blockFactor);
    }

    // UB 切分：4 份输入/输出队列空间 + Tanh 高阶 API 的 float 中间临时空间
    const int64_t tmpBytesPerElem = (typeSize == FP16_SIZE) ? TANH_TMP_BYTES_FP16 : TANH_TMP_BYTES_FP32;
    const int64_t bytesPerElem = QUEUE_DATA_NUM * typeSize + tmpBytesPerElem;
    int64_t ubFactor = FloorAlign(static_cast<int64_t>(ubSize) / bytesPerElem, blockAlign);
    if (ubFactor < blockAlign) {
        ubFactor = blockAlign;
    }

    tiling->totalNum = totalNum;
    tiling->blockFactor = blockFactor;
    tiling->ubFactor = ubFactor;

    context->SetBlockDim(usedCoreNum);

    // 根据输入 dtype 选择 tilingKey
    uint64_t tilingKey;
    if (dataType == ge::DT_FLOAT16 || dataType == ge::DT_BF16) {
        tilingKey = GET_TPL_TILING_KEY(TANH_TPL_SCH_MODE_0);
    } else {
        tilingKey = GET_TPL_TILING_KEY(TANH_TPL_SCH_MODE_1);
    }
    context->SetTilingKey(tilingKey);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForTanh([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

struct TanhCompileInfo {};

IMPL_OP_OPTILING(Tanh).Tiling(TanhTilingFunc).TilingParse<TanhCompileInfo>(TilingParseForTanh);

} // namespace optiling
