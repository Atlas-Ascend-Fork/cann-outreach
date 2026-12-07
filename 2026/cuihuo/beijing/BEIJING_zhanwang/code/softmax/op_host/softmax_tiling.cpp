/*!
 * \file softmax_tiling.cpp
 * \brief Softmax 算子 Tiling 实现
 *
 * 将输入视为 [outer, axisLen, inner]（axisLen = shape[dim]，支持负向/内部轴），
 * inner==1 时切片连续，按 tileLen 分片；inner>1 时按 innerBlock 列块并行。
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
constexpr int64_t MIN_SPLIT_THRESHOLD = 1024;
constexpr int64_t UB_RESERVE = 8192;
constexpr int64_t ALIGN_TILE = 64;
constexpr int64_t ALIGN_IB = 8;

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

    auto inputShape = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputShape);
    const gert::Shape& shape = inputShape->GetStorageShape();
    int64_t rank = shape.GetDimNum();

    // 输入 dtype -> dtypeSel / 元素字节
    auto inputDesc = context->GetInputDesc(0);
    ge::DataType dtype = (inputDesc != nullptr) ? inputDesc->GetDataType() : ge::DT_FLOAT;
    int64_t dtypeSel = 1;       // 1=float32
    int64_t dtypeSize = 4;      // 字节
    if (dtype == ge::DT_FLOAT16) {
        dtypeSel = 0;
        dtypeSize = 2;
    } else if (dtype == ge::DT_BF16) {
        dtypeSel = 2;
        dtypeSize = 2;
    }

    // 由 dim 属性计算 [outer, axisLen, inner]
    int64_t outer = 1;
    int64_t axisLen = 1;
    int64_t inner = 1;
    if (rank > 0) {
        int64_t dim = -1;
        auto attrs = context->GetAttrs();
        if (attrs != nullptr) {
            const int64_t* dimPtr = attrs->GetInt(0);
            if (dimPtr != nullptr) {
                dim = *dimPtr;
            }
        }
        if (dim < 0) {
            dim += rank;
        }
        if (dim < 0) {
            dim = 0;
        }
        if (dim >= rank) {
            dim = rank - 1;
        }
        for (int64_t i = 0; i < dim; ++i) {
            outer *= shape.GetDim(i);
        }
        axisLen = shape.GetDim(dim);
        for (int64_t i = dim + 1; i < rank; ++i) {
            inner *= shape.GetDim(i);
        }
    }
    if (axisLen <= 0) {
        axisLen = 1;
    }
    if (inner <= 0) {
        inner = 1;
    }
    if (outer <= 0) {
        outer = 1;
    }
    int64_t totalNum = outer * axisLen * inner;

    int64_t usable = (static_cast<int64_t>(ubSize) > UB_RESERVE) ?
                     (static_cast<int64_t>(ubSize) - UB_RESERVE) : static_cast<int64_t>(ubSize);

    int64_t tileLen = 1;
    int64_t innerBlock = 1;
    int64_t blocksPerInner = 1;

    if (inner == 1) {
        // 连续行：输入/输出各 2 份 + float 工作区 + 规约临时区
        int64_t bytesPerElem = 4 * dtypeSize + 8;
        int64_t maxTile = FloorAlign(usable / bytesPerElem, ALIGN_TILE);
        if (maxTile < ALIGN_TILE) {
            maxTile = ALIGN_TILE;
        }
        tileLen = (axisLen < maxTile) ? axisLen : maxTile;
        if (tileLen < 1) {
            tileLen = 1;
        }
    } else {
        // 列块：输入/输出各 2 份 + rowF + colMax + colSum
        int64_t bytesPerElem = 4 * dtypeSize + 12;
        int64_t maxIb = FloorAlign(usable / bytesPerElem, ALIGN_IB);
        if (maxIb < ALIGN_IB) {
            maxIb = ALIGN_IB;
        }
        // 外层并行度不足时，通过切分 inner 增加任务组，使核心尽量跑满
        int64_t desiredBlocks = 1;
        if (outer < coreNum) {
            desiredBlocks = CeilDiv(coreNum, outer);
            if (desiredBlocks < 1) {
                desiredBlocks = 1;
            }
        }
        int64_t ib = CeilAlign(CeilDiv(inner, desiredBlocks), ALIGN_IB);
        if (ib > maxIb) {
            ib = maxIb;
        }
        if (ib > inner) {
            ib = inner;
        }
        if (ib < 1) {
            ib = 1;
        }
        innerBlock = ib;
        blocksPerInner = CeilDiv(inner, innerBlock);
    }

    int64_t totalGroups = outer * blocksPerInner;
    if (totalGroups < 1) {
        totalGroups = 1;
    }
    int64_t blockDim = (coreNum < totalGroups) ? coreNum : totalGroups;
    if (blockDim < 1) {
        blockDim = 1;
    }
    int64_t groupsPerCore = CeilDiv(totalGroups, blockDim);
    if (groupsPerCore < 1) {
        groupsPerCore = 1;
    }

    tiling->totalNum = totalNum;
    tiling->outer = outer;
    tiling->axisLen = axisLen;
    tiling->inner = inner;
    tiling->innerBlock = innerBlock;
    tiling->blocksPerInner = blocksPerInner;
    tiling->totalGroups = totalGroups;
    tiling->groupsPerCore = groupsPerCore;
    tiling->tileLen = tileLen;
    tiling->dtypeSel = dtypeSel;

    context->SetBlockDim(static_cast<uint32_t>(blockDim));
    context->SetTilingKey(GET_TPL_TILING_KEY(SOFTMAX_TPL_SCH_MODE_0));
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForSoftmax([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

struct SoftmaxCompileInfo {};

IMPL_OP_OPTILING(Softmax).Tiling(SoftmaxTilingFunc).TilingParse<SoftmaxCompileInfo>(TilingParseForSoftmax);

} // namespace optiling
