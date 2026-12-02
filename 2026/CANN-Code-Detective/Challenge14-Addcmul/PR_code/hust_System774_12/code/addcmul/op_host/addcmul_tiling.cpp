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
    auto inputShape = context->GetInputShape(0);
    auto inputDesc = context->GetInputDesc(0);
    auto attrs = context->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context, inputShape);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputDesc);
    OP_CHECK_NULL_WITH_CONTEXT(context, attrs);
    // value 是 op_def 中第一个属性；保留 float 精度传入 kernel。
    const float* value = attrs->GetFloat(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, value);

    const auto dtype = inputDesc->GetDataType();
    OP_CHECK_IF(dtype != ge::DT_FLOAT && dtype != ge::DT_FLOAT16,
                OP_LOGE(context, "Only float32 and float16 are supported"), return ge::GRAPH_FAILED);
    const int64_t typeSize = dtype == ge::DT_FLOAT16 ? 2 : TYPE_SIZE;
    const int64_t alignElements = 32 / typeSize;
    const int64_t totalNum = EnsureNotScalar(inputShape->GetStorageShape()).GetShapeSize();
    OP_CHECK_IF(totalNum < 0, OP_LOGE(context, "Invalid input shape"), return ge::GRAPH_FAILED);

    // 本题三路输入同形状、同类型，使用相同的核间切分及 GM 偏移。
    for (size_t i = 1; i < 3; ++i) {
        auto shape = context->GetInputShape(i);
        auto desc = context->GetInputDesc(i);
        OP_CHECK_NULL_WITH_CONTEXT(context, shape);
        OP_CHECK_NULL_WITH_CONTEXT(context, desc);
        const auto& currentShape = shape->GetStorageShape();
        const auto& baseShape = inputShape->GetStorageShape();
        OP_CHECK_IF(desc->GetDataType() != dtype || currentShape.GetDimNum() != baseShape.GetDimNum(),
                    OP_LOGE(context, "Inputs must have the same shape and dtype"), return ge::GRAPH_FAILED);
        for (size_t dim = 0; dim < baseShape.GetDimNum(); ++dim) {
            OP_CHECK_IF(currentShape.GetDim(dim) != baseShape.GetDim(dim),
                        OP_LOGE(context, "Inputs must have the same shape"), return ge::GRAPH_FAILED);
        }
    }

    // 三入一出均为双缓冲：8 * typeSize；另有三个 float32 临时缓冲。
    const uint64_t reservedBytes = 1024;
    OP_CHECK_IF(ubSize <= reservedBytes, OP_LOGE(context, "Insufficient UB size"), return ge::GRAPH_FAILED);
    const int64_t bytesPerElement = 8 * typeSize + 3 * sizeof(float);
    int64_t ubCapacity = (ubSize - reservedBytes) / bytesPerElement;
    ubCapacity = ubCapacity < 8192 ? ubCapacity : 8192;
    ubCapacity = ubCapacity / alignElements * alignElements;
    OP_CHECK_IF(ubCapacity == 0, OP_LOGE(context, "Insufficient UB capacity"), return ge::GRAPH_FAILED);

    // 每核至少约 1024 个元素，核起点和 UB 分块均按 32 字节对齐。
    int64_t blockNum = (totalNum + MIN_SPLIT_THRESHOLD - 1) / MIN_SPLIT_THRESHOLD;
    blockNum = blockNum < coreNum ? blockNum : coreNum;
    blockNum = blockNum > 0 ? blockNum : 1;
    const int64_t elementsPerBlock = (totalNum + blockNum - 1) / blockNum;
    int64_t blockFactor = (elementsPerBlock + alignElements - 1) / alignElements * alignElements;
    blockFactor = blockFactor > 0 ? blockFactor : alignElements;
    blockNum = (totalNum + blockFactor - 1) / blockFactor;
    blockNum = blockNum > 0 ? blockNum : 1;

    tiling->totalNum = totalNum;
    tiling->blockFactor = blockFactor;
    tiling->ubFactor = blockFactor < ubCapacity ? blockFactor : ubCapacity;
    tiling->value = *value;
    context->GetRawTilingData()->SetDataSize(sizeof(AddcmulTilingData));
    context->SetBlockDim(static_cast<uint32_t>(blockNum));

    // 根据输入 dtype 选择 tilingKey
    uint64_t tilingKey;
    if (inputDesc != nullptr && (inputDesc->GetDataType() == ge::DT_FLOAT16 || inputDesc->GetDataType() == ge::DT_BF16)) {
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
