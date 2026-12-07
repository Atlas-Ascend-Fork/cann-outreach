/*!
 * \file softmax_tiling.cpp
 * \brief Softmax 算子 Tiling 实现
 *
 * 计算式：y = exp(x - max(x, dim)) / sum(exp(x - max(x, dim)), dim)
 *
 * Tiling 主要工作：
 *   1. 归一化并校验 dim，把输入形状折叠成 [O, A, I]（A 为 softmax 轴）；
 *   2. 依据 I 是否为 1 选择计算路径（LAST / NONLAST）；
 *   3. 在 UB 预算内计算每个 UB 批次的规模（rowChunk / iTile / aChunk）；
 *   4. 设置 blockDim 与 tiling key（tiling key 只随 dtype 变化）。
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
constexpr int64_t TYPE_SIZE = 4;
constexpr int64_t MIN_SPLIT_THRESHOLD = 1024;
// UB 预留（框架/栈等），不参与数据 buffer 预算
constexpr int64_t UB_RESERVE_BYTES = 32768;
// kernel 侧规约临时区：RED_TMP_FLOATS(2048) 个 float + 8 个 float 的标量结果槽
constexpr int64_t RED_FIXED_BYTES = (2048 + 8) * 4;
// LAST 路径每批最多行数（受 DataCopyPad blockCount 限制）
constexpr int64_t MAX_ROW_CHUNK = 2048;
// NONLAST 路径沿 A 轴每批搬运的最大行数
constexpr int64_t A_CHUNK = 16;
// NONLAST 路径沿 A 轴每批搬运的最大行数上限（自适应放大）
constexpr int64_t MAX_A_CHUNK = 64;

static const gert::Shape g_vec_1_shape = {1};

static inline const gert::Shape& EnsureNotScalar(const gert::Shape& in_shape) {
    if (in_shape.GetDimNum() == 0) {
        return g_vec_1_shape;
    }
    return in_shape;
}

static inline int64_t CeilDivInt(int64_t value, int64_t divisor)
{
    if (divisor <= 0) {
        return value;
    }
    return (value + divisor - 1) / divisor;
}

static inline int64_t AlignUpInt(int64_t value, int64_t align)
{
    if (align <= 0) {
        return value;
    }
    return (value + align - 1) / align * align;
}

static inline int64_t AlignDownInt(int64_t value, int64_t align)
{
    if (align <= 0) {
        return value;
    }
    return value / align * align;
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

static inline uint64_t CalcTilingKey(ge::DataType dtype)
{
    if (dtype == ge::DT_FLOAT16) {
        return GET_TPL_TILING_KEY(SOFTMAX_TPL_SCH_MODE_0);
    }
    if (dtype == ge::DT_FLOAT) {
        return GET_TPL_TILING_KEY(SOFTMAX_TPL_SCH_MODE_1);
    }
    return GET_TPL_TILING_KEY(SOFTMAX_TPL_SCH_MODE_2);
}

// 空 tensor（totalNum == 0）：不搬运任何数据，kernel 直接返回，blockDim 取 1
static inline void FillEmptyTiling(SoftmaxTilingData* tiling)
{
    tiling->totalNum = 0;
    tiling->blockFactor = 1;
    tiling->ubFactor = 0;
    tiling->outer = 0;
    tiling->axis = 0;
    tiling->inner = 0;
    tiling->mode = 0;
    tiling->strideRow = 8;
    tiling->rowChunk = 1;
    tiling->taskCount = 1;
    tiling->iTile = 8;
    tiling->aChunk = 1;
    tiling->reserved = 0;
}

static ge::graphStatus SoftmaxTilingFunc(gert::TilingContext* context)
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

    SoftmaxTilingData* tiling = context->GetTilingData<SoftmaxTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);

    auto inputDesc = context->GetInputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputDesc);
    ge::DataType dtype = inputDesc->GetDataType();
    OP_CHECK_IF(dtype != ge::DT_FLOAT16 && dtype != ge::DT_FLOAT && dtype != ge::DT_BF16,
                OP_LOGE(context, "Softmax only support float16/float32/bfloat16, but got %d", static_cast<int32_t>(dtype)),
                return ge::GRAPH_FAILED);

    const int64_t itemSize = (dtype == ge::DT_FLOAT) ? 4 : 2;
    const int64_t blockElem = 32 / itemSize; // 32B 对应的元素个数

    // ---- 形状与 dim ----
    const gert::StorageShape* xShape = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, xShape);
    const gert::Shape& inShape = EnsureNotScalar(xShape->GetStorageShape());
    int64_t rank = static_cast<int64_t>(inShape.GetDimNum());

    auto attrs = context->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context, attrs);
    const int64_t* dimPtr = attrs->GetAttrPointer<int64_t>(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, dimPtr);
    int64_t dim = *dimPtr;

    int64_t normDim = dim;
    if (normDim < 0) {
        normDim += rank;
    }
    OP_CHECK_IF(normDim < 0 || normDim >= rank,
                OP_LOGE(context, "Softmax attr dim(%ld) is out of range for rank(%ld)", dim, rank),
                return ge::GRAPH_FAILED);

    int64_t outer = 1;
    int64_t axisLen = 1;
    int64_t inner = 1;
    for (int64_t d = 0; d < rank; ++d) {
        int64_t s = inShape.GetDim(d);
        OP_CHECK_IF(s < 0, OP_LOGE(context, "Softmax does not support dynamic shape, dim(%ld) = %ld", d, s),
                    return ge::GRAPH_FAILED);
        if (d < normDim) {
            outer *= s;
        } else if (d == normDim) {
            axisLen = s;
        } else {
            inner *= s;
        }
    }

    const int64_t totalNum = outer * axisLen * inner;

    // ---- UB 预算 ----
    int64_t ubBudget = static_cast<int64_t>(ubSize) - UB_RESERVE_BYTES;
    if (ubBudget < static_cast<int64_t>(ubSize) / 2) {
        ubBudget = static_cast<int64_t>(ubSize) / 2;
    }
    OP_CHECK_IF(ubBudget < 4 * RED_FIXED_BYTES, OP_LOGE(context, "UB size(%lu) is too small for Softmax", ubSize),
                return ge::GRAPH_FAILED);

    tiling->totalNum = totalNum;
    tiling->outer = outer;
    tiling->axis = axisLen;
    tiling->inner = inner;
    tiling->reserved = 0;

    if (totalNum == 0) {
        FillEmptyTiling(tiling);
        context->SetBlockDim(1);
        context->SetTilingKey(CalcTilingKey(dtype));
        return ge::GRAPH_SUCCESS;
    }

    const int64_t dataBudget = ubBudget - RED_FIXED_BYTES;

    if (inner == 1) {
        // ---- LAST：逐行规约 ----
        const int64_t strideRow = AlignUpInt(axisLen, blockElem);
        const int64_t rowBytes = strideRow * itemSize;
        // 16bit 类型额外需要一份 float 计算 buffer
        const int64_t perRowBytes = rowBytes + ((itemSize == 4) ? 0 : strideRow * 4);
        int64_t rowChunk = dataBudget / perRowBytes;
        if (rowChunk < 1) {
            rowChunk = 1;
        }
        if (rowChunk > MAX_ROW_CHUNK) {
            rowChunk = MAX_ROW_CHUNK;
        }
        tiling->mode = 0;
        tiling->strideRow = strideRow;
        tiling->rowChunk = rowChunk;
        tiling->taskCount = outer;
        tiling->iTile = blockElem;
        tiling->aChunk = 1;
        tiling->blockFactor = CeilDivInt(outer, coreNum);
        tiling->ubFactor = rowChunk * strideRow;

        int64_t blockDim = (outer < coreNum) ? outer : coreNum;
        context->SetBlockDim(static_cast<uint32_t>(blockDim));
    } else {
        // ---- NONLAST：按 (o, iTile) 任务沿 A 轴三趟流式处理 ----
        // 列 tile 必须按 32B 对齐（fp32 -> 8 个元素，16bit -> 16 个元素），否则 UB 行首地址
        // 不满足向量指令与 MTE 的对齐要求。
        // 每列字节：列 max/列 sum 累加器（各 1 个 float）+ A_CHUNK 行的输入与 float buffer
        const int64_t perColBytes = 8 + A_CHUNK * 4 + ((itemSize == 4) ? 0 : A_CHUNK * 2);
        int64_t maxCols = AlignDownInt(dataBudget / perColBytes, blockElem);
        if (maxCols < blockElem) {
            maxCols = blockElem;
        }

        // 先按「填满多核」和「不超过 UB 上限」两个目标确定每任务列数
        int64_t wantTiles = CeilDivInt(inner, maxCols);
        int64_t fillTiles = CeilDivInt(coreNum, outer);
        int64_t capTiles = CeilDivInt(inner, blockElem);
        if (fillTiles > capTiles) {
            fillTiles = capTiles;
        }
        if (fillTiles < 1) {
            fillTiles = 1;
        }
        if (fillTiles > wantTiles) {
            wantTiles = fillTiles;
        }
        if (wantTiles < 1) {
            wantTiles = 1;
        }
        int64_t iTile = AlignUpInt(CeilDivInt(inner, wantTiles), blockElem);
        if (iTile > maxCols) {
            iTile = maxCols;
        }
        if (iTile < blockElem) {
            iTile = blockElem;
        }

        // 列数确定后自适应放大每批沿 A 轴的行数（不超过 UB 预算）
        int64_t perRowBytes = iTile * (itemSize + ((itemSize == 4) ? 0 : 4));
        int64_t aChunk = (dataBudget - 8 * iTile) / (perRowBytes > 0 ? perRowBytes : 1);
        if (aChunk > MAX_A_CHUNK) {
            aChunk = MAX_A_CHUNK;
        }
        if (aChunk < 1) {
            aChunk = 1;
        }

        const int64_t nTiles = CeilDivInt(inner, iTile);
        const int64_t taskCount = outer * nTiles;
        tiling->mode = 1;
        tiling->iTile = iTile;
        tiling->aChunk = aChunk;
        tiling->taskCount = taskCount;
        tiling->strideRow = 0;
        tiling->rowChunk = aChunk;
        tiling->blockFactor = CeilDivInt(taskCount, coreNum);
        tiling->ubFactor = aChunk * iTile;

        int64_t blockDim = (taskCount < coreNum) ? taskCount : coreNum;
        context->SetBlockDim(static_cast<uint32_t>(blockDim));
    }

    context->SetTilingKey(CalcTilingKey(dtype));
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForSoftmax([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

struct SoftmaxCompileInfo {};

IMPL_OP_OPTILING(Softmax).Tiling(SoftmaxTilingFunc).TilingParse<SoftmaxCompileInfo>(TilingParseForSoftmax);

} // namespace optiling
