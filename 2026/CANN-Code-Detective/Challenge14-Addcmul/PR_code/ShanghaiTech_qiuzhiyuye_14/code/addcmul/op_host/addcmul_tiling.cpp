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

    // 总元素数量：三输入同形状（不支持广播），以 input 为准
    const gert::StorageShape* inputShape = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputShape);
    const gert::Shape& originShape = inputShape->GetOriginShape();
    int64_t totalNum = 1;
    for (size_t i = 0; i < originShape.GetDimNum(); i++) {
        totalNum *= originShape.GetDim(i);
    }

    // 输入数据字节宽度：float16/bf16 为 2 字节，float 为 4 字节
    int64_t itemSize = TYPE_SIZE;
    auto inputDesc = context->GetInputDesc(0);
    if (inputDesc != nullptr && (inputDesc->GetDataType() == ge::DT_FLOAT16 || inputDesc->GetDataType() == ge::DT_BF16)) {
        itemSize = 2;
    }

    // 标量属性 value（唯一 attr，index=0）
    float value = 1.0f;
    const gert::RuntimeAttrs* attrs = context->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context, attrs);
    if (attrs->GetAttrNum() > 0) {
        const float* valuePtr = attrs->GetFloat(0);
        if (valuePtr != nullptr) {
            value = *valuePtr;
        }
    }

    // 核间切分：元素量不足时减少参与核数，避免过度切分
    int64_t usedCoreNum = coreNum;
    if (totalNum < coreNum * MIN_SPLIT_THRESHOLD) {
        usedCoreNum = (totalNum >= MIN_SPLIT_THRESHOLD) ? (totalNum / MIN_SPLIT_THRESHOLD) : 1;
    }
    usedCoreNum = usedCoreNum < 1 ? 1 : usedCoreNum;
    int64_t blockFactor = CeilDiv(totalNum, usedCoreNum);

    // UB 切分：3 输入 + 1 输出共 4 类队列 x 双缓冲；float16 路径另需 2 个 fp32 临时 buffer
    int64_t alignElems = 32 / itemSize;
    int64_t perElemBytes = itemSize * 8 + (itemSize == 2 ? 8 : 0);
    int64_t usableUbBytes = static_cast<int64_t>(ubSize) * 8 / 10;
    int64_t ubFactor = FloorDiv(usableUbBytes, perElemBytes);
    ubFactor = FloorAlign(ubFactor, alignElems);
    if (ubFactor < alignElems) {
        ubFactor = alignElems;
    }
    if (blockFactor > 0 && ubFactor > blockFactor) {
        ubFactor = blockFactor;
    }

    tiling->totalNum = totalNum;
    tiling->blockFactor = blockFactor;
    tiling->ubFactor = ubFactor;
    tiling->value = value;

    context->SetBlockDim(totalNum > 0 ? usedCoreNum : 1);

    // 根据输入 dtype 选择 tilingKey
    uint64_t tilingKey;
    if (itemSize == 2) {
        tilingKey = GET_TPL_TILING_KEY(ADDCMUL_TPL_SCH_MODE_0);
    } else {
        tilingKey = GET_TPL_TILING_KEY(ADDCMUL_TPL_SCH_MODE_1);
    }
    context->SetTilingKey(tilingKey);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForAddcmul([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

struct AddcmulCompileInfo {};

IMPL_OP_OPTILING(Addcmul).Tiling(AddcmulTilingFunc).TilingParse<AddcmulCompileInfo>(TilingParseForAddcmul);

} // namespace optiling
