/*!
 * \file softmax_tiling.cpp
 * \brief Softmax 算子 Tiling 实现
 *
 * 将输入视为 [outer, reduce, inner] 三维，沿 reduce 轴做 softmax。
 *   mode 0: inner == 1，每个归约切片在 GM 中连续，按行分配多核
 *   mode 1: inner > 1，按 (outer, innerBlock) 切任务，任务间多核并行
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
constexpr int64_t BASE_INNER_BLOCK = 64;
constexpr int64_t MAX_REDUCE_CHUNK = 256;
constexpr int64_t REDUCE_TMP_BYTES = 8192;

static inline int64_t CeilDivI64(int64_t a, int64_t b)
{
    return (a + b - 1) / b;
}

static inline int64_t AlignUpI64(int64_t value, int64_t align)
{
    return (value + align - 1) / align * align;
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
    const gert::StorageShape* xShapePtr = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, xShapePtr);
    const gert::Shape& shape = xShapePtr->GetStorageShape();
    int64_t rank = static_cast<int64_t>(shape.GetDimNum());
    OP_CHECK_IF(rank < 1, OP_LOGE(context, "input rank must be >= 1"), return ge::GRAPH_FAILED);

    int64_t dim = -1;
    auto attrs = context->GetAttrs();
    if (attrs != nullptr) {
        const int64_t* dimPtr = attrs->GetAttrPointer<int64_t>(0);
        if (dimPtr != nullptr) {
            dim = *dimPtr;
        }
    }
    int64_t axis = dim < 0 ? dim + rank : dim;
    OP_CHECK_IF(axis < 0 || axis >= rank, OP_LOGE(context, "dim is out of range"), return ge::GRAPH_FAILED);

    int64_t outer = 1;
    int64_t inner = 1;
    for (int64_t i = 0; i < axis; ++i) {
        outer *= shape.GetDim(i);
    }
    int64_t reduce = shape.GetDim(axis);
    for (int64_t i = axis + 1; i < rank; ++i) {
        inner *= shape.GetDim(i);
    }
    OP_CHECK_IF(reduce <= 0, OP_LOGE(context, "reduce dim must be positive"), return ge::GRAPH_FAILED);

    uint64_t ubSize = 0;
    int64_t coreNum = 1;
    OP_CHECK_IF(GetPlatformInfo(context, ubSize, coreNum) != ge::GRAPH_SUCCESS,
                OP_LOGE(context, "GetPlatformInfo error"), return ge::GRAPH_FAILED);

    auto inputDesc = context->GetInputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputDesc);
    ge::DataType dtype = inputDesc->GetDataType();
    int64_t elemSize = (dtype == ge::DT_FLOAT) ? 4 : 2;

    SoftmaxTilingData* tiling = context->GetTilingData<SoftmaxTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);
    tiling->outer = outer;
    tiling->reduce = reduce;
    tiling->inner = inner;

    const int64_t ubBudget = static_cast<int64_t>(ubSize) * 2 / 3;

    if (inner == 1) {
        // 末轴连续: 每个 outer 行独立做 softmax
        tiling->mode = 0;
        int64_t blockDim = coreNum < outer ? coreNum : outer;
        if (blockDim < 1) {
            blockDim = 1;
        }
        tiling->coreNum = blockDim;
        tiling->rowsPerCore = CeilDivI64(outer, blockDim);

        const int64_t alignT = 32 / elemSize;
        const int64_t padStrideT = AlignUpI64(reduce, alignT);
        const int64_t padReduceF = AlignUpI64(reduce, 8);
        int64_t perRowBytes = padStrideT * elemSize * 2;  // 输入 + 输出各一份
        if (elemSize != 4) {
            perRowBytes += padReduceF * 4;
        }
        int64_t budget = ubBudget - REDUCE_TMP_BYTES - 128;
        if (budget < perRowBytes) {
            budget = perRowBytes;
        }
        int64_t rowsPerTile = budget / perRowBytes;
        if (rowsPerTile < 1) {
            rowsPerTile = 1;
        }
        tiling->rowsPerTile = rowsPerTile;
        tiling->totalTasks = 0;
        tiling->tasksPerCore = 0;
        tiling->innerBlock = 0;
        tiling->reduceChunk = 0;
    } else {
        // 内部轴归约: [reduce, inner] 的列向 softmax
        tiling->mode = 1;
        const int64_t alignT = 32 / elemSize;
        int64_t innerBlock = AlignUpI64(BASE_INNER_BLOCK, alignT);
        int64_t chunks = CeilDivI64(inner, innerBlock);
        int64_t totalTasks = outer * chunks;
        if (totalTasks < coreNum) {
            int64_t needChunks = CeilDivI64(coreNum, outer > 0 ? outer : 1);
            int64_t candidate = (CeilDivI64(inner, needChunks) / alignT) * alignT;
            if (candidate < alignT) {
                candidate = alignT;
            }
            if (candidate < innerBlock) {
                innerBlock = candidate;
            }
            chunks = CeilDivI64(inner, innerBlock);
            totalTasks = outer * chunks;
        }
        if (totalTasks < 1) {
            totalTasks = 1;
        }

        int64_t perRowBytes = innerBlock * elemSize;
        if (elemSize != 4) {
            perRowBytes += innerBlock * 4;
        }
        int64_t accBytes = 2 * AlignUpI64(innerBlock, 8) * 4;
        int64_t budget = ubBudget - accBytes - 4096;
        if (budget < perRowBytes) {
            budget = perRowBytes;
        }
        int64_t reduceChunk = budget / perRowBytes;
        if (reduceChunk > MAX_REDUCE_CHUNK) {
            reduceChunk = MAX_REDUCE_CHUNK;
        }
        if (reduceChunk > reduce) {
            reduceChunk = reduce;
        }
        if (reduceChunk < 1) {
            reduceChunk = 1;
        }

        int64_t blockDim = coreNum < totalTasks ? coreNum : totalTasks;
        if (blockDim < 1) {
            blockDim = 1;
        }
        tiling->totalTasks = totalTasks;
        tiling->coreNum = blockDim;
        tiling->tasksPerCore = CeilDivI64(totalTasks, blockDim);
        tiling->innerBlock = innerBlock;
        tiling->reduceChunk = reduceChunk;
        tiling->rowsPerCore = 0;
        tiling->rowsPerTile = 0;
    }

    context->SetBlockDim(static_cast<uint32_t>(tiling->coreNum));

    OP_CHECK_IF(
        GetWorkspaceSize(context) != ge::GRAPH_SUCCESS,
        OP_LOGE(context, "GetWorkspaceSize error"),
        return ge::GRAPH_FAILED);

    uint64_t tilingKey = 0;
    switch (dtype) {
        case ge::DT_FLOAT16:
            tilingKey = GET_TPL_TILING_KEY(SOFTMAX_TPL_SCH_MODE_0);
            break;
        case ge::DT_FLOAT:
            tilingKey = GET_TPL_TILING_KEY(SOFTMAX_TPL_SCH_MODE_1);
            break;
        case ge::DT_BF16:
            tilingKey = GET_TPL_TILING_KEY(SOFTMAX_TPL_SCH_MODE_2);
            break;
        default:
            OP_LOGE(context, "unsupported dtype %d", static_cast<int32_t>(dtype));
            return ge::GRAPH_FAILED;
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
