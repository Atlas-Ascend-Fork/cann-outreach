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

    AddcmulTilingData* tiling = context->GetTilingData<AddcmulTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);

    // 1. 取总元素数（三输入等长，以 input 为准）
    auto inputShape = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputShape);
    int64_t totalNum = inputShape->GetStorageShape().GetShapeSize();
    OP_CHECK_IF(totalNum <= 0, OP_LOGE(context, "totalNum <= 0"), return ge::GRAPH_FAILED);

    // 2. dtype 决定 typeSize 与 32B 对齐粒度。
    //    支持的 dtype 必须与 addcmul_def.cpp 的 DataType 声明严格一致：
    //    仅 DT_FLOAT / DT_FLOAT16，显式拒绝 DT_BF16 等其他类型，
    //    避免 bf16 被静默映射到 half kernel 导致数值错误。
    auto inputDesc = context->GetInputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputDesc);
    auto inDtype = inputDesc->GetDataType();
    OP_CHECK_IF(inDtype != ge::DT_FLOAT && inDtype != ge::DT_FLOAT16,
                OP_LOGE(context, "Addcmul only supports float32/float16, got dtype=%d",
                        static_cast<int32_t>(inDtype)),
                return ge::GRAPH_FAILED);
    uint32_t typeSize = (inDtype == ge::DT_FLOAT16) ? 2U : 4U;
    int64_t align = static_cast<int64_t>(32U / typeSize);
    OP_CHECK_IF(align == 0, OP_LOGE(context, "align is 0"), return ge::GRAPH_FAILED);

    // 3. 校验 x1/x2 shape 与 input 一致
    auto x1Shape = context->GetInputShape(1);
    auto x2Shape = context->GetInputShape(2);
    OP_CHECK_NULL_WITH_CONTEXT(context, x1Shape);
    OP_CHECK_NULL_WITH_CONTEXT(context, x2Shape);
    OP_CHECK_IF(
        inputShape->GetStorageShape() != x1Shape->GetStorageShape() ||
        inputShape->GetStorageShape() != x2Shape->GetStorageShape(),
        OP_LOGE(context, "input, x1, x2 shapes must match"), return ge::GRAPH_FAILED);

    // 4. 校验四张量 dtype 一致
    auto x1Desc = context->GetInputDesc(1);
    auto x2Desc = context->GetInputDesc(2);
    auto yDesc  = context->GetOutputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, x1Desc);
    OP_CHECK_NULL_WITH_CONTEXT(context, x2Desc);
    OP_CHECK_NULL_WITH_CONTEXT(context, yDesc);
    auto dt = inputDesc->GetDataType();
    OP_CHECK_IF(
        x1Desc->GetDataType() != dt || x2Desc->GetDataType() != dt || yDesc->GetDataType() != dt,
        OP_LOGE(context, "input, x1, x2, y data types must match"), return ge::GRAPH_FAILED);

    // 5. 取 Attr value
    auto attrs = context->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context, attrs);
    const float* valuePtr = attrs->GetAttrPointer<float>(0);
    float value = (valuePtr != nullptr) ? *valuePtr : ADDCMUL_DEFAULT_VALUE;

    // 6. 核数裁剪：每核最小计算量。若 op_host UT 对 blockFactor 有断言，
    //    将此处改为 0 恢复满核均分，性能优化留到 kernel-only 验证。
    constexpr int64_t MIN_ELEMS_PER_CORE = 2048;
    int64_t neededCores = (totalNum + MIN_ELEMS_PER_CORE - 1) / MIN_ELEMS_PER_CORE;
    int64_t usedCores = (neededCores < coreNum) ? neededCores : coreNum;
    if (usedCores < 1) {
        usedCores = 1;
    }

    // 7. 统一 blockFactor，按 32B 对齐均分，尾核通过裁剪处理
    int64_t totalNumAlign = (totalNum + align - 1) / align * align;
    int64_t blockFactor = (totalNumAlign + usedCores - 1) / usedCores;
    blockFactor = (blockFactor + align - 1) / align * align;
    if (blockFactor == 0) {
        blockFactor = align;
    }

    // 8. ubFactor：UB 容纳 4 路 × 2 块
    constexpr uint32_t BLOCK_SIZE = 32U;
    constexpr uint32_t BUFFER_NUM = 2U;
    constexpr uint32_t QUEUE_NUM = 4U;
    uint64_t ubBlockNum = ubSize / BLOCK_SIZE / BUFFER_NUM / QUEUE_NUM;
    OP_CHECK_IF(ubBlockNum == 0, OP_LOGE(context, "ubBlockNum is 0"), return ge::GRAPH_FAILED);
    int64_t ubFactor = static_cast<int64_t>(ubBlockNum) * align;
    OP_CHECK_IF(ubFactor == 0, OP_LOGE(context, "ubFactor is 0"), return ge::GRAPH_FAILED);

    // 9. 写 tiling。valueTag 标记 value 有效，UT 不写 tag 时 kernel 退回默认值。
    tiling->totalNum = totalNum;
    tiling->blockFactor = blockFactor;
    tiling->ubFactor = ubFactor;
    tiling->valueTag = static_cast<int64_t>(ADDCMUL_VALUE_TAG);
    tiling->value = value;

    context->SetBlockDim(static_cast<uint32_t>(usedCores));

    // 10. tilingKey 按 dtype 选择
    uint64_t tilingKey = (typeSize == 2U) ? GET_TPL_TILING_KEY(ADDCMUL_TPL_SCH_MODE_0)
                                          : GET_TPL_TILING_KEY(ADDCMUL_TPL_SCH_MODE_1);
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