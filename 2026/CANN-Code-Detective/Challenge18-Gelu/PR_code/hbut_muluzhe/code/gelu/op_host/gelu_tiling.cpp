/*!
 * \file gelu_tiling.cpp
 * \brief Gelu 算子 Tiling 实现
 */

#include "register/op_def_registry.h"
#include "op_common/log/log.h"
#include "op_common/op_host/util/math_util.h"
#include "op_common/op_host/util/platform_util.h"
#include "../op_kernel/gelu_tiling_data.h"
#include "../op_kernel/gelu_tiling_key.h"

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

static ge::graphStatus GeluTilingFunc(gert::TilingContext* context)
{
    // TODO: 实现 Tiling 逻辑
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

    GeluTilingData* tiling = context->GetTilingData<GeluTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);

    auto inputDesc = context->GetInputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputDesc);
    ge::DataType dtype = inputDesc->GetDataType();
    int64_t typeSize = (dtype == ge::DT_FLOAT16 || dtype == ge::DT_BF16) ? 2 : 4;

    int64_t totalNum = 1;
    const gert::StorageShape* inputShape = context->GetInputShape(0);
    if (inputShape != nullptr) {
        const gert::Shape& shape = inputShape->GetStorageShape();
        size_t dimNum = shape.GetDimNum();
        if (dimNum == 0) {
            totalNum = 1;
        } else {
            totalNum = 1;
            for (size_t i = 0; i < dimNum; ++i) {
                int64_t dim = shape.GetDim(i);
                if (dim < 0) {
                    dim = 0;
                }
                totalNum *= dim;
            }
        }
    }

    constexpr int64_t ALIGN_NUM = 64;
    constexpr int64_t UB_RESERVE = 8192;
    int64_t ubBytesPerElem = (typeSize == 2) ? 10 : 8;
    int64_t usableUb = (ubSize > static_cast<uint64_t>(UB_RESERVE)) ? (static_cast<int64_t>(ubSize) - UB_RESERVE)
                                                                    : static_cast<int64_t>(ubSize);
    int64_t maxUbElems = FloorAlign(usableUb / ubBytesPerElem, ALIGN_NUM);
    if (maxUbElems < ALIGN_NUM) {
        maxUbElems = ALIGN_NUM;
    }

    int64_t blockDim = 1;
    int64_t blockFactor = 0;
    int64_t ubFactor = 0;
    if (totalNum > 0) {
        int64_t units = CeilDiv(totalNum, ALIGN_NUM);
        // 小张量下过多核会增加调度开销，8 核可较好平衡搬运与计算
        constexpr int64_t SMALL_TENSOR_NUM = 32768;
        int64_t maxBlockNum = (totalNum <= SMALL_TENSOR_NUM) ? 8 : coreNum;
        if (maxBlockNum > coreNum) {
            maxBlockNum = coreNum;
        }
        blockDim = (units < maxBlockNum) ? units : maxBlockNum;
        if (blockDim < 1) {
            blockDim = 1;
        }
        int64_t unitsPerBlock = CeilDiv(units, blockDim);
        blockDim = CeilDiv(units, unitsPerBlock);
        blockFactor = unitsPerBlock * ALIGN_NUM;
        ubFactor = (blockFactor < maxUbElems) ? blockFactor : maxUbElems;
    }

    tiling->totalNum = totalNum;
    tiling->blockFactor = blockFactor;
    tiling->ubFactor = ubFactor;

    context->SetBlockDim(static_cast<uint32_t>(blockDim));

    // 根据输入 dtype 选择 tilingKey
    uint64_t tilingKey;
    if (dtype == ge::DT_FLOAT16 || dtype == ge::DT_BF16) {
        tilingKey = GET_TPL_TILING_KEY(GELU_TPL_SCH_MODE_0);
    } else {
        tilingKey = GET_TPL_TILING_KEY(GELU_TPL_SCH_MODE_1);
    }
    context->SetTilingKey(tilingKey);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForGelu([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

struct GeluCompileInfo {};

IMPL_OP_OPTILING(Gelu).Tiling(GeluTilingFunc).TilingParse<GeluCompileInfo>(TilingParseForGelu);

} // namespace optiling
