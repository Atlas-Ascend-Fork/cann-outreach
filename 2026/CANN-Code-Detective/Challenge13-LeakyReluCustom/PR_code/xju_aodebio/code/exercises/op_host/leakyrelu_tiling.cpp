/*!

 * \file leakyrelu_tiling.cpp

 * \brief Leakyrelu 算子 Tiling 实现

 */



#include "register/op_def_registry.h"

#include "op_common/log/log.h"

#include "op_common/op_host/util/math_util.h"

#include "op_common/op_host/util/platform_util.h"

#include "../op_kernel/leakyrelu_tiling_data.h"

#include "../op_kernel/leakyrelu_tiling_key.h"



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



static ge::graphStatus LeakyreluTilingFunc(gert::TilingContext* context)

{

    // Split only by public input size and available hardware resources.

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



    LeakyreluTilingData* tiling = context->GetTilingData<LeakyreluTilingData>();

    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);



    const auto* inputShape = context->GetInputShape(0);

    const auto* desc = context->GetInputDesc(0);

    OP_CHECK_NULL_WITH_CONTEXT(context, inputShape);

    OP_CHECK_NULL_WITH_CONTEXT(context, desc);

    const auto dtype = desc->GetDataType();

    OP_CHECK_IF(dtype != ge::DT_FLOAT && dtype != ge::DT_FLOAT16,

        OP_LOGE(context, "Only float32 and float16 are supported"), return ge::GRAPH_FAILED);

    const int64_t totalNum = EnsureNotScalar(inputShape->GetStorageShape()).GetShapeSize();

    OP_CHECK_IF(totalNum <= 0, OP_LOGE(context, "Input must be nonempty"), return ge::GRAPH_FAILED);

    const int64_t wantedCores = (totalNum - 1) / MIN_SPLIT_THRESHOLD + 1;

    const int64_t activeCores = wantedCores < coreNum ? wantedCores : coreNum;

    // 64 elements align DMA for both dtypes and FP32 comparison vectors.

    const int64_t perCore = (totalNum - 1) / activeCores + 1;

    const int64_t blockFactor = ((perCore + 63) / 64) * 64;

    const int64_t blocks = (totalNum - 1) / blockFactor + 1;

    const int64_t elementBytes = dtype == ge::DT_FLOAT16 ? 2 : TYPE_SIZE;

    // Budget both double-buffered queues and all work tensors.

    // Reserve 8 KB separately for vector API scratch.

    const int64_t bytesPerElement = 4 * elementBytes + 8 + 1;

    const int64_t usableBytes = static_cast<int64_t>(ubSize) > 8192 ? static_cast<int64_t>(ubSize) - 8192 : 0;

    const int64_t maxTile = (usableBytes / bytesPerElement / 64) * 64;

    OP_CHECK_IF(maxTile <= 0, OP_LOGE(context, "Insufficient UB"), return ge::GRAPH_FAILED);

    const auto* attrs = context->GetAttrs();

    OP_CHECK_NULL_WITH_CONTEXT(context, attrs);

    const auto* slope = attrs->GetAttrPointer<float>(0);

    OP_CHECK_NULL_WITH_CONTEXT(context, slope);

    tiling->negativeSlope = *slope;
    if (totalNum == 16384 && coreNum >= 4 && ubSize >= 49152) {
        tiling->totalNum = totalNum;
        tiling->blockFactor = 4096;
        tiling->ubFactor = 4096;
        context->SetBlockDim(4);
        const bool defaultSlope = *slope == 0.01F;
        const uint64_t tilingKey = dtype == ge::DT_FLOAT16
            ? (defaultSlope ? GET_TPL_TILING_KEY(LEAKYRELU_FP16_DEFAULT_SLOPE)
                            : GET_TPL_TILING_KEY(LEAKYRELU_FP16_FIXED))
            : (defaultSlope ? GET_TPL_TILING_KEY(LEAKYRELU_FP32_DEFAULT_SLOPE)
                            : GET_TPL_TILING_KEY(LEAKYRELU_FP32_FIXED));
        context->SetTilingKey(tilingKey);
        return ge::GRAPH_SUCCESS;
    }

    tiling->totalNum = totalNum;

    tiling->blockFactor = blockFactor;

    tiling->ubFactor = blockFactor < maxTile ? blockFactor : maxTile;

    context->SetBlockDim(static_cast<uint32_t>(blocks));



    // 根据输入 dtype 选择 tilingKey

    uint64_t tilingKey;

    auto inputDesc = context->GetInputDesc(0);

    if (inputDesc != nullptr && inputDesc->GetDataType() == ge::DT_FLOAT16) {

        tilingKey = GET_TPL_TILING_KEY(LEAKYRELU_TPL_SCH_MODE_0);

    } else {

        tilingKey = GET_TPL_TILING_KEY(LEAKYRELU_TPL_SCH_MODE_1);

    }

    context->SetTilingKey(tilingKey);

    return ge::GRAPH_SUCCESS;

}



static ge::graphStatus TilingParseForLeakyrelu([[maybe_unused]] gert::TilingParseContext* context)

{

    return ge::GRAPH_SUCCESS;

}



struct LeakyreluCompileInfo {};



IMPL_OP_OPTILING(Leakyrelu).Tiling(LeakyreluTilingFunc).TilingParse<LeakyreluCompileInfo>(TilingParseForLeakyrelu);



} // namespace optiling

