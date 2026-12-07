/*!
 * \file softmax_tiling.cpp
 * \brief Softmax 算子 Tiling 实现
 */

#include "register/op_def_registry.h"
#include "op_common/log/log.h"
#include "op_common/op_host/util/math_util.h"
#include "op_common/op_host/util/platform_util.h"
#include "../op_kernel/softmax_tiling_data.h"
#include "../op_kernel/softmax_tiling_key.h"

namespace optiling {

using Ops::Base::CeilDiv;
using Ops::Base::CeilAlign;
using Ops::Base::FloorDiv;
using Ops::Base::FloorAlign;
using Ops::Base::GetUbBlockSize;

constexpr uint32_t WS_SYS_SIZE = 0U;
constexpr int64_t SMX_UB_BLOCK_BYTES = 32;
constexpr int64_t SMX_MAX_ROWS_PER_COPY = 4095;
constexpr int64_t SMX_UB_BUDGET_RATIO_NUM = 8;   // UB 预算 = ubSize * 8 / 10
constexpr int64_t SMX_UB_BUDGET_RATIO_DEN = 10;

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

static ge::graphStatus SoftmaxTilingFunc(gert::TilingContext* context)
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

    // 输入 dtype -> 元素字节数
    auto inputDesc = context->GetInputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputDesc);
    const ge::DataType dtype = inputDesc->GetDataType();
    int64_t typeSize = 4;
    if (dtype == ge::DT_FLOAT16 || dtype == ge::DT_BF16) {
        typeSize = 2;
    }

    // 输入 shape -> [outerSize, axisSize, innerSize]
    const gert::StorageShape* inputShapePtr = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputShapePtr);
    const gert::Shape& shape = EnsureNotScalar(inputShapePtr->GetStorageShape());
    const int64_t rank = static_cast<int64_t>(shape.GetDimNum());

    int64_t dim = -1;
    const gert::RuntimeAttrs* attrs = context->GetAttrs();
    if (attrs != nullptr) {
        const int64_t* dimPtr = attrs->GetAttrPointer<int64_t>(0);
        if (dimPtr != nullptr) {
            dim = *dimPtr;
        }
    }
    if (dim < 0) {
        dim += rank;
    }
    if (dim < 0 || dim >= rank) {
        dim = rank - 1;
    }

    int64_t outerSize = 1;
    int64_t axisSize = 1;
    int64_t innerSize = 1;
    for (int64_t i = 0; i < rank; ++i) {
        const int64_t dimSize = shape.GetDim(static_cast<size_t>(i));
        if (i < dim) {
            outerSize *= dimSize;
        } else if (i == dim) {
            axisSize = dimSize;
        } else {
            innerSize *= dimSize;
        }
    }
    if (outerSize < 1) {
        outerSize = 1;
    }
    if (innerSize < 1) {
        innerSize = 1;
    }
    const int64_t totalNum = outerSize * axisSize * innerSize;

    SoftmaxTilingData* tiling = context->GetTilingData<SoftmaxTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);

    // 外层按核切分
    int64_t blockOuter = CeilDiv(outerSize, coreNum);
    if (blockOuter < 1) {
        blockOuter = 1;
    }
    int64_t usedCore = CeilDiv(outerSize, blockOuter);
    if (usedCore < 1) {
        usedCore = 1;
    }
    if (usedCore > coreNum) {
        usedCore = coreNum;
    }

    const int64_t alignElems = SMX_UB_BLOCK_BYTES / typeSize;
    const int64_t budget = static_cast<int64_t>(ubSize) * SMX_UB_BUDGET_RATIO_NUM / SMX_UB_BUDGET_RATIO_DEN;

    tiling->totalNum = totalNum;
    tiling->outerSize = outerSize;
    tiling->axisSize = axisSize;
    tiling->innerSize = innerSize;
    tiling->blockOuter = blockOuter;
    tiling->blockFactor = blockOuter * axisSize * innerSize;

    if (innerSize <= 1) {
        // 行路径：单次可处理的 axis 元素数（含 ReduceMax 临时 buffer 开销）
        int64_t tileElems = FloorAlign(budget / (2 * typeSize + 5), alignElems);
        if (tileElems < alignElems) {
            tileElems = alignElems;
        }
        if (axisSize > 0 && tileElems > CeilAlign(axisSize, alignElems)) {
            tileElems = CeilAlign(axisSize, alignElems);
        }
        tiling->tileElems = tileElems;
        tiling->laneCap = 0;
        tiling->chunkRows = 0;
        tiling->ubFactor = tileElems;
    } else {
        // 通用路径：laneCap 个 inner 元素 * chunkRows 行同时驻留 UB
        int64_t maxLane = FloorAlign(budget / (2 * typeSize + 12), alignElems);
        if (maxLane < alignElems) {
            maxLane = alignElems;
        }
        int64_t laneCap = CeilAlign(innerSize, alignElems);
        if (laneCap > maxLane) {
            laneCap = maxLane;
        }
        const int64_t rowStrideMax = CeilAlign(laneCap, alignElems);
        const int64_t vecBytes = CeilAlign(laneCap * 4, SMX_UB_BLOCK_BYTES);
        const int64_t fixedBytes = 2 * vecBytes;
        const int64_t perRowBytes = rowStrideMax * (2 * typeSize + 4);
        int64_t rows = (budget - fixedBytes) / perRowBytes;
        if (rows < 1) {
            rows = 1;
        }
        if (rows > SMX_MAX_ROWS_PER_COPY) {
            rows = SMX_MAX_ROWS_PER_COPY;
        }
        tiling->tileElems = 0;
        tiling->laneCap = laneCap;
        tiling->chunkRows = rows;
        tiling->ubFactor = rows;
    }

    context->SetBlockDim(static_cast<uint32_t>(usedCore));

    // 根据输入 dtype 选择 tilingKey
    uint64_t tilingKey;
    if (dtype == ge::DT_FLOAT16) {
        tilingKey = GET_TPL_TILING_KEY(SOFTMAX_TPL_SCH_MODE_0);
    } else if (dtype == ge::DT_BF16) {
        tilingKey = GET_TPL_TILING_KEY(SOFTMAX_TPL_SCH_MODE_2);
    } else {
        tilingKey = GET_TPL_TILING_KEY(SOFTMAX_TPL_SCH_MODE_1);
    }
    context->SetTilingKey(tilingKey);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForSoftmax([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

struct SoftmaxCompileInfo {};

IMPL_OP_OPTILING(Softmax).Tiling(SoftmaxTilingFunc).TilingParse<SoftmaxCompileInfo>(TilingParseForSoftmax);

} // namespace optiling
