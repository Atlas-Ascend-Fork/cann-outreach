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
constexpr int64_t UB_RESERVE_SIZE = 48 * 1024;  // UB 预留空间
constexpr int64_t LAST_CHUNK_CAP = 16384;       // 末轴模式单次处理元素上限
constexpr int64_t INTERNAL_CHUNK_B = 64;        // 内部非末轴模式单次搬运列数
constexpr int64_t INTERNAL_MAX_ROWS = 128;      // 内部非末轴模式单次最大搬运行数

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

    SoftmaxTilingData* tiling = context->GetTilingData<SoftmaxTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);

    // 根据输入 dtype 选择 tilingKey
    auto inputDesc = context->GetInputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputDesc);
    ge::DataType dtype = inputDesc->GetDataType();
    int64_t typeSize = 0;
    uint64_t tilingKey = 0;
    if (dtype == ge::DT_FLOAT16) {
        typeSize = 2;
        tilingKey = GET_TPL_TILING_KEY(SOFTMAX_TPL_SCH_MODE_0);
    } else if (dtype == ge::DT_FLOAT) {
        typeSize = 4;
        tilingKey = GET_TPL_TILING_KEY(SOFTMAX_TPL_SCH_MODE_1);
    } else if (dtype == ge::DT_BF16) {
        typeSize = 2;
        tilingKey = GET_TPL_TILING_KEY(SOFTMAX_TPL_SCH_MODE_2);
    } else {
        OP_LOGE(context, "Softmax: unsupported input dtype");
        return ge::GRAPH_FAILED;
    }
    context->SetTilingKey(tilingKey);

    // 输入 shape 与 dim 属性归一化
    auto xShapePtr = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, xShapePtr);
    gert::Shape xShape = EnsureNotScalar(xShapePtr->GetStorageShape());
    int64_t rank = static_cast<int64_t>(xShape.GetDimNum());

    auto attrs = context->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context, attrs);
    const int64_t* dimPtr = attrs->GetAttrPointer<int64_t>(0);
    int64_t dim = (dimPtr == nullptr) ? -1 : *dimPtr;
    if (dim < 0) {
        dim += rank;
    }
    OP_CHECK_IF(
        dim < 0 || dim >= rank, OP_LOGE(context, "Softmax: dim attr is out of range"), return ge::GRAPH_FAILED);

    // 分解为 outer x axis x inner 三段
    int64_t outer = 1;
    int64_t axis = static_cast<int64_t>(xShape.GetDim(static_cast<size_t>(dim)));
    int64_t inner = 1;
    for (int64_t i = 0; i < dim; ++i) {
        outer *= static_cast<int64_t>(xShape.GetDim(static_cast<size_t>(i)));
    }
    for (int64_t i = dim + 1; i < rank; ++i) {
        inner *= static_cast<int64_t>(xShape.GetDim(static_cast<size_t>(i)));
    }
    int64_t totalNum = outer * axis * inner;

    tiling->totalNum = totalNum;
    tiling->outer = outer;
    tiling->axis = axis;
    tiling->inner = inner;
    tiling->lastAxis = (inner == 1) ? 1 : 0;
    tiling->blockFactor = 1;
    tiling->ubFactor = 0;
    tiling->chunkA = 1;
    tiling->chunkB = 1;

    if (totalNum <= 0) {
        context->SetBlockDim(1);
        return ge::GRAPH_SUCCESS;
    }

    int64_t avail = static_cast<int64_t>(ubSize);
    if (avail > UB_RESERVE_SIZE) {
        avail -= UB_RESERVE_SIZE;
    } else {
        avail = avail / 2;
    }
    if (avail < 32) {
        avail = 32;
    }

    int64_t blockDim = 1;
    if (inner == 1) {
        // 归约轴为末轴：数据按行连续，逐行（或逐行分段）处理
        int64_t perElem = 2 * typeSize + 8;  // 输入 + 输出 + float 中间量 + reduce 临时量
        int64_t chunkN = avail / perElem;
        if (chunkN > axis) {
            chunkN = axis;
        }
        if (chunkN > LAST_CHUNK_CAP) {
            chunkN = LAST_CHUNK_CAP;
        }
        if (chunkN < 1) {
            chunkN = 1;
        }
        tiling->ubFactor = chunkN;
        tiling->chunkA = 1;
        tiling->chunkB = chunkN;
        int64_t units = outer;
        blockDim = (units < coreNum) ? units : coreNum;
        tiling->blockFactor = CeilDiv(units, blockDim);
    } else {
        // 归约轴为内部非末轴：按列分块（列方向连续），每个列块沿归约轴三趟处理
        int64_t cols = (inner < INTERNAL_CHUNK_B) ? inner : INTERNAL_CHUNK_B;
        int64_t alignedCols = CeilAlign(cols * typeSize, 32L) / typeSize;
        int64_t perRow = alignedCols * (2 * typeSize + 4);  // 每行：输入 + 输出 + float 中间量
        int64_t rows = avail / perRow;
        if (rows > INTERNAL_MAX_ROWS) {
            rows = INTERNAL_MAX_ROWS;
        }
        if (rows > axis) {
            rows = axis;
        }
        if (rows < 1) {
            rows = 1;
        }
        tiling->chunkA = rows;
        tiling->chunkB = cols;
        tiling->ubFactor = rows * cols;
        int64_t colTiles = CeilDiv(inner, cols);
        int64_t units = outer * colTiles;
        blockDim = (units < coreNum) ? units : coreNum;
        tiling->blockFactor = CeilDiv(units, blockDim);
    }

    if (blockDim < 1) {
        blockDim = 1;
    }
    context->SetBlockDim(static_cast<uint32_t>(blockDim));
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForSoftmax([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

struct SoftmaxCompileInfo {};

IMPL_OP_OPTILING(Softmax).Tiling(SoftmaxTilingFunc).TilingParse<SoftmaxCompileInfo>(TilingParseForSoftmax);

} // namespace optiling
