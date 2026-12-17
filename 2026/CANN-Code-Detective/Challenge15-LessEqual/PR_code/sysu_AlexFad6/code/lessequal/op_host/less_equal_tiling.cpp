/*!
 * \file less_equal_tiling.cpp
 * \brief LessEqual 算子 Tiling 实现
 */

#include <algorithm>

#include "register/op_def_registry.h"
#include "op_common/log/log.h"
#include "op_common/op_host/util/math_util.h"
#include "op_common/op_host/util/platform_util.h"
#include "graph/utils/type_utils.h"
#include "../op_kernel/less_equal_tiling_data.h"
#include "../op_kernel/less_equal_tiling_key.h"

namespace optiling {

using Ops::Base::CeilDiv;
using Ops::Base::CeilAlign;
using Ops::Base::FloorDiv;
using Ops::Base::FloorAlign;
using Ops::Base::GetUbBlockSize;

constexpr uint32_t WS_SYS_SIZE = 0U;
// kernel 侧每个元素占用的 UB 字节数（静态块布局，已按 2 倍预留）
//   fp32: x1/x2(4+4) + 1.0/sel 两个 half tile(4) + mask(1/8) + y(1) ≈ 13.1 -> 预留 32
//   fp16: x1/x2(2+2) + 两个 half tile(4) + mask(1/8) + y(1) ≈ 9.1 -> 预留 24
constexpr int64_t UB_BYTES_PER_ELEM_FP32 = 32;
constexpr int64_t UB_BYTES_PER_ELEM_FP16 = 24;
// 小 shape 下控制核数，避免核间调度开销盖过计算收益
constexpr int64_t ELEMS_PER_BLOCK = 4096;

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
    // 1. 输入 dtype / shape
    auto inputDesc = context->GetInputDesc(0);
    auto inputShape = context->GetInputShape(0);
    OP_CHECK_IF(inputDesc == nullptr, OP_LOGE(context, "LessEqual: input desc is nullptr"),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(inputShape == nullptr, OP_LOGE(context, "LessEqual: input shape is nullptr"),
                return ge::GRAPH_FAILED);

    ge::DataType dataType = inputDesc->GetDataType();
    OP_CHECK_IF(dataType != ge::DT_FLOAT && dataType != ge::DT_FLOAT16,
                OP_LOGE(context, "LessEqual: unsupported input dtype %d", static_cast<int32_t>(dataType)),
                return ge::GRAPH_FAILED);
    const bool isHalf = (dataType == ge::DT_FLOAT16);
    const int32_t dtypeSize = static_cast<int32_t>(ge::GetSizeByDataType(dataType));
    OP_CHECK_IF(dtypeSize <= 0, OP_LOGE(context, "LessEqual: invalid dtype size"), return ge::GRAPH_FAILED);
    const int64_t alignNum = std::max<int64_t>(32 / dtypeSize, 1);

    // 2. 平台信息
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

    // 3. 切分参数
    const int64_t totalNum = inputShape->GetStorageShape().GetShapeSize();
    OP_CHECK_IF(totalNum < 0, OP_LOGE(context, "LessEqual: invalid shape size %ld", totalNum),
                return ge::GRAPH_FAILED);

    int64_t blockDim = 1;
    int64_t blockFactor = alignNum;
    int64_t ubFactor = alignNum;

    if (totalNum > 0) {
        blockDim = std::min<int64_t>(coreNum, std::max<int64_t>(CeilDiv(totalNum, ELEMS_PER_BLOCK), 1));
        blockFactor = CeilAlign(CeilDiv(totalNum, blockDim), alignNum);
        blockDim = CeilDiv(totalNum, blockFactor);

        int64_t bytesPerElem = isHalf ? UB_BYTES_PER_ELEM_FP16 : UB_BYTES_PER_ELEM_FP32;
        int64_t maxUbFactor = alignNum;
        if (ubSize > 0) {
            maxUbFactor = FloorAlign(static_cast<int64_t>(ubSize) / bytesPerElem, alignNum);
            maxUbFactor = std::max<int64_t>(maxUbFactor, alignNum);
        }
        ubFactor = std::min<int64_t>(blockFactor, maxUbFactor);
    }

    // 4. 写入 tilingData
    LessEqualTilingData* tiling = context->GetTilingData<LessEqualTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);
    tiling->totalNum = totalNum;
    tiling->blockFactor = blockFactor;
    tiling->ubFactor = ubFactor;

    context->SetBlockDim(static_cast<uint32_t>(blockDim));

    // 5. 根据输入 dtype 选择 tilingKey：0 -> half，1 -> float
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
