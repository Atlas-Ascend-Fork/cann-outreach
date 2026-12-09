/*!
 * \file softmax_tiling.cpp
 * \brief Softmax 算子 Tiling 实现
 *
 * 将任意 1-5 维输入按 dim 分解为 outer x axisLen x inner:
 *   inner == 1 -> 行路径(每行一个连续切片), 按行数分核;
 *   inner > 1  -> 跨步路径(列切片), 按 (outer, innerTile) 任务分核。
 * UB 预算(每元素字节): 双缓冲输入/输出 4*dsize + fp32 中间/work/max/sum 16B。
 */

#include "register/op_def_registry.h"
#include "op_common/log/log.h"
#include "op_common/op_host/util/math_util.h"
#include "op_common/op_host/util/platform_util.h"
#include "../op_kernel/softmax_tiling_data.h"
#include "../op_kernel/softmax_tiling_key.h"

namespace optiling {

using Ops::Base::CeilDiv;

constexpr uint32_t WS_SYS_SIZE = 0U;
constexpr int64_t UB_RESERVE = 8192;  // 系统/栈预留
constexpr int64_t UB_SLACK = 320;     // 标量缓冲与对齐余量
constexpr int64_t PATH_LAST_DIM = 0;
constexpr int64_t PATH_STRIDED = 1;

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

    // 输入 shape 与 dim 属性(支持负轴)
    const gert::StorageShape* inStoragePtr = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inStoragePtr);
    const gert::Shape& shape = EnsureNotScalar(inStoragePtr->GetStorageShape());
    const int64_t rank = static_cast<int64_t>(shape.GetDimNum());

    auto attrs = context->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context, attrs);
    const int64_t* dimPtr = attrs->GetAttrPointer<int64_t>(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, dimPtr);
    int64_t dim = *dimPtr;
    if (dim < 0) {
        dim += rank;
    }
    OP_CHECK_IF(dim < 0 || dim >= rank, OP_LOGE(context, "dim out of range"), return ge::GRAPH_FAILED);

    int64_t outer = 1;
    int64_t inner = 1;
    for (int64_t i = 0; i < dim; i++) {
        outer *= shape.GetDim(i);
    }
    for (int64_t i = dim + 1; i < rank; i++) {
        inner *= shape.GetDim(i);
    }
    const int64_t axisLen = shape.GetDim(dim);
    const int64_t totalNum = outer * axisLen * inner;

    // dtype -> 元素大小与 kernel 模板
    auto inputDesc = context->GetInputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputDesc);
    const ge::DataType dtype = inputDesc->GetDataType();
    const int64_t dsize = (dtype == ge::DT_FLOAT) ? 4 : 2;

    // UB 容量(元素数): 4*dsize(双缓冲 IO) + 16(fp32/work/max/sum) 每元素
    const int64_t ubAvail = static_cast<int64_t>(ubSize) - UB_RESERVE - UB_SLACK;
    const int64_t perElemBytes = 4 * dsize + 16;
    const int64_t cap = ubAvail / perElemBytes;
    OP_CHECK_IF(cap < 1, OP_LOGE(context, "UB too small"), return ge::GRAPH_FAILED);

    int64_t path = PATH_LAST_DIM;
    int64_t innerTile = 0;
    int64_t rowChunk = 0;
    int64_t totalTasks = 0;
    if (inner == 1) {
        path = PATH_LAST_DIM;
        rowChunk = (axisLen < cap) ? axisLen : cap;
        totalTasks = outer;
    } else {
        path = PATH_STRIDED;
        innerTile = (inner < cap) ? inner : cap;
        totalTasks = outer * CeilDiv(inner, innerTile);
    }

    const int64_t blockDim = (totalTasks < coreNum) ? totalTasks : coreNum;
    const int64_t tasksPerCore = CeilDiv(totalTasks, blockDim);

    tiling->totalNum = totalNum;
    tiling->outer = outer;
    tiling->axisLen = axisLen;
    tiling->inner = inner;
    tiling->path = path;
    tiling->tasksPerCore = tasksPerCore;
    tiling->innerTile = innerTile;
    tiling->rowChunk = rowChunk;

    context->SetBlockDim(blockDim);

    // 根据输入 dtype 选择 tilingKey: 0 = float16, 1 = float32, 2 = bfloat16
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
