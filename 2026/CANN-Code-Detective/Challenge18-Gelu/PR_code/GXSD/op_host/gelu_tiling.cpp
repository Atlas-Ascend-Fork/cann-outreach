/*!
 * \file gelu_tiling.cpp
 * \brief Gelu 算子 Tiling 实现
 *
 * 切分策略：
 *   - shape 各维相乘得到 totalLength，按核均分并做 32B 对齐；
 *   - 小 shape 少开核（每核至少 MIN_SPLIT_THRESHOLD 个元素），16K 元素落在 4 核；
 *   - ubFactor 由 UB 预算反推（输入/输出各 2 份 + 2 块 fp32 scratch，共 40B/元素），
 *     再夹到 blockFactor，保证每个核一个 tile。
 */

#include <limits>

#include "register/op_def_registry.h"
#include "op_common/log/log.h"
#include "op_common/op_host/util/math_util.h"
#include "op_common/op_host/util/platform_util.h"
#include "../op_kernel/gelu_tiling_data.h"
#include "../op_kernel/gelu_tiling_key.h"

namespace optiling {

using Ops::Base::CeilDiv;
using Ops::Base::CeilAlign;
using Ops::Base::FloorAlign;

constexpr uint32_t WS_SYS_SIZE = 0U;
constexpr int64_t UB_ALIGN_BYTES = 32;              // 32B 对齐粒度
constexpr int64_t UB_BYTES_PER_ELEM = 40;           // x/y 双缓冲 4*sizeof(T) + 2 块 scratch
constexpr int64_t UB_RESERVED_BYTES = 16 * 1024;    // TPipe/队列元数据与对齐余量
constexpr int64_t MIN_SPLIT_THRESHOLD = 4096;       // 小 shape 每核最小元素数

struct BlockSplit {
    int64_t blockFactor = 1;
    int64_t usedBlockNum = 1;
};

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

static ge::graphStatus GetInputDtype(gert::TilingContext* context, ge::DataType& dtype)
{
    auto inputDesc = context->GetInputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputDesc);
    dtype = inputDesc->GetDataType();
    OP_CHECK_IF(dtype != ge::DT_FLOAT && dtype != ge::DT_FLOAT16,
        OP_LOGE(context, "Gelu supports float32/float16 only"), return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus GetElementCount(gert::TilingContext* context, int64_t& totalNum)
{
    auto inputShape = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputShape);
    const gert::Shape& shape = inputShape->GetStorageShape();
    if (shape.GetDimNum() == 0) {
        totalNum = 1;
        return ge::GRAPH_SUCCESS;
    }
    int64_t count = 1;
    for (size_t i = 0; i < shape.GetDimNum(); ++i) {
        const int64_t dim = shape.GetDim(i);
        OP_CHECK_IF(dim < 0, OP_LOGE(context, "input shape has negative dim"), return ge::GRAPH_FAILED);
        const int64_t divisor = (dim == 0) ? 1 : dim;
        OP_CHECK_IF(count > std::numeric_limits<int64_t>::max() / divisor,
            OP_LOGE(context, "input element count overflows"), return ge::GRAPH_FAILED);
        count *= dim;
    }
    totalNum = count;
    return ge::GRAPH_SUCCESS;
}

static BlockSplit CalcBlockSplit(int64_t totalNum, int64_t coreNum, int64_t alignElems)
{
    BlockSplit split;
    int64_t blockNum = coreNum;
    if (totalNum < coreNum * MIN_SPLIT_THRESHOLD) {
        blockNum = (totalNum == 0) ? 1 : CeilDiv(totalNum, MIN_SPLIT_THRESHOLD);
    }
    if (blockNum == 0) {
        blockNum = 1;
    }
    split.blockFactor = CeilAlign(CeilDiv(totalNum, blockNum), alignElems);
    if (split.blockFactor == 0) {
        split.blockFactor = alignElems;
    }
    split.usedBlockNum = (totalNum == 0) ? 1 : CeilDiv(totalNum, split.blockFactor);
    if (split.usedBlockNum == 0) {
        split.usedBlockNum = 1;
    }
    return split;
}

static int64_t CalcUbFactor(uint64_t ubSize, int64_t alignElems, int64_t blockFactor)
{
    int64_t ubFactor = FloorAlign(
        (static_cast<int64_t>(ubSize) - UB_RESERVED_BYTES) / UB_BYTES_PER_ELEM, alignElems);
    if (ubFactor == 0) {
        ubFactor = alignElems;
    }
    if (ubFactor > blockFactor) {
        ubFactor = blockFactor;
    }
    return ubFactor;
}

static uint64_t SelectTilingKey(ge::DataType dtype)
{
    if (dtype == ge::DT_FLOAT16) {
        return GET_TPL_TILING_KEY(GELU_TPL_SCH_MODE_0);
    }
    return GET_TPL_TILING_KEY(GELU_TPL_SCH_MODE_1);
}

static ge::graphStatus GeluTilingFunc(gert::TilingContext* context)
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

    GeluTilingData* tiling = context->GetTilingData<GeluTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);

    ge::DataType dtype = ge::DT_FLOAT;
    OP_CHECK_IF(
        GetInputDtype(context, dtype) != ge::GRAPH_SUCCESS,
        OP_LOGE(context, "GetInputDtype error"),
        return ge::GRAPH_FAILED);
    const int64_t typeSize = (dtype == ge::DT_FLOAT16) ? 2 : 4;
    const int64_t alignElems = UB_ALIGN_BYTES / typeSize;

    int64_t totalNum = 0;
    OP_CHECK_IF(
        GetElementCount(context, totalNum) != ge::GRAPH_SUCCESS,
        OP_LOGE(context, "GetElementCount error"),
        return ge::GRAPH_FAILED);

    const BlockSplit split = CalcBlockSplit(totalNum, coreNum, alignElems);
    const int64_t ubFactor = CalcUbFactor(ubSize, alignElems, split.blockFactor);

    tiling->totalNum = totalNum;
    tiling->blockFactor = split.blockFactor;
    tiling->ubFactor = ubFactor;

    context->SetBlockDim(static_cast<uint32_t>(split.usedBlockNum));
    context->SetTilingKey(SelectTilingKey(dtype));
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForGelu([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

struct GeluCompileInfo {};

IMPL_OP_OPTILING(Gelu).Tiling(GeluTilingFunc).TilingParse<GeluCompileInfo>(TilingParseForGelu);

} // namespace optiling
