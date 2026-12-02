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
constexpr int64_t HOST_BUFFER_NUM = 2;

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

    // 三路输入 shape 必须一致（本算子不支持广播），否则 kernel 按 totalNum 统一搬运会越界
    auto inputShapePtr = context->GetInputShape(0);
    auto x1ShapePtr    = context->GetInputShape(1);
    auto x2ShapePtr    = context->GetInputShape(2);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputShapePtr);
    OP_CHECK_NULL_WITH_CONTEXT(context, x1ShapePtr);
    OP_CHECK_NULL_WITH_CONTEXT(context, x2ShapePtr);

    const gert::Shape& inputShape = inputShapePtr->GetStorageShape();
    const gert::Shape& x1Shape    = x1ShapePtr->GetStorageShape();
    const gert::Shape& x2Shape    = x2ShapePtr->GetStorageShape();

    if (!(inputShape == x1Shape) || !(inputShape == x2Shape)) {
        OP_LOGE(context,
                "Addcmul: input/x1/x2 shape mismatch, input dim=%zu size=%ld, "
                "x1 dim=%zu size=%ld, x2 dim=%zu size=%ld",
                inputShape.GetDimNum(), inputShape.GetShapeSize(),
                x1Shape.GetDimNum(),    x1Shape.GetShapeSize(),
                x2Shape.GetDimNum(),    x2Shape.GetShapeSize());
        return ge::GRAPH_FAILED;
    }

    int64_t totalNum = inputShape.GetShapeSize();

    auto inputDesc = context->GetInputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputDesc);
    ge::DataType dtype = inputDesc->GetDataType();
    int64_t typeSize = (dtype == ge::DT_FLOAT16 || dtype == ge::DT_BF16) ? 2 : 4;

    if (totalNum == 0) {
        tiling->totalNum = 0;
        tiling->blockFactor = 1;
        tiling->ubFactor = 1;
        tiling->value = 1.0f;
        context->SetBlockDim(1);
        uint64_t tilingKey = (dtype == ge::DT_FLOAT16 || dtype == ge::DT_BF16)
                                 ? GET_TPL_TILING_KEY(ADDCMUL_TPL_SCH_MODE_0)
                                 : GET_TPL_TILING_KEY(ADDCMUL_TPL_SCH_MODE_1);
        context->SetTilingKey(tilingKey);
        return ge::GRAPH_SUCCESS;
    }

    int64_t alignElem = 32 / typeSize; // 32B 对齐元素数

    // 每个核处理的元素数，向上对齐到 32B
    int64_t blockFactor = CeilDiv(totalNum, coreNum);
    blockFactor = CeilAlign(blockFactor, alignElem);
    int64_t usedCoreNum = CeilDiv(totalNum, blockFactor);
    if (usedCoreNum > coreNum) {
        usedCoreNum = coreNum;
    }
    if (usedCoreNum < 1) {
        usedCoreNum = 1;
    }

    // 3 个输入队列 + 1 个输出队列，每个队列 BUFFER_NUM 份
    int64_t ubFactor = ubSize / (HOST_BUFFER_NUM * 4 * typeSize);
    ubFactor = FloorAlign(ubFactor, alignElem);
    if (ubFactor < 1) {
        ubFactor = 1;
    }
    if (ubFactor > blockFactor) {
        ubFactor = blockFactor;
    }

    tiling->totalNum = totalNum;
    tiling->blockFactor = blockFactor;
    tiling->ubFactor = ubFactor;

    // 获取标量属性 value
    float value = 1.0f;
    auto attrs = context->GetAttrs();
    if (attrs != nullptr) {
        auto valuePtr = attrs->GetAttrPointer<float>(0);
        if (valuePtr != nullptr) {
            value = *valuePtr;
        }
    }
    tiling->value = value;

    context->SetBlockDim(usedCoreNum);

    uint64_t tilingKey;
    if (dtype == ge::DT_FLOAT16 || dtype == ge::DT_BF16) {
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