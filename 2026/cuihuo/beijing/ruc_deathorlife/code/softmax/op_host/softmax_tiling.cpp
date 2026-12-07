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

constexpr uint32_t WS_SYS_SIZE = 0U;
constexpr int64_t UB_ALIGN_ELEMS = 16;       // 16 个元素 = 32B/64B，保证向量基址对齐
constexpr int64_t LAST_AXIS_RESERVED = 32768; // last-axis 预留：归约临时区 + 统计量
constexpr int64_t NONLAST_RESERVED = 4096;    // 非 last-axis 预留：队列元数据等
constexpr int64_t MAX_TILE_ELEMS = 16384;     // 控制基础 Reduce 的临时区规模
constexpr int64_t TARGET_ITEMS_PER_CORE = 1;
constexpr int64_t ROW_TILE_TARGET = 32;       // 非 last-axis 成组搬入的目标行数
constexpr int64_t LAST_CHUNK_ROWS = 16;       // last-axis 小 reduce 成组处理的行数
constexpr int64_t LAST_CHUNK_MAX_REDUCE = 128; // last-axis 小 reduce 成组路径的 reduce 上限

static ge::graphStatus GetPlatformInfo(gert::TilingContext* context, uint64_t& ubSize, int64_t& coreNum)
{
    fe::PlatFormInfos* platformInfoPtr = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfoPtr);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfoPtr);
    coreNum = ascendcPlatform.GetCoreNumAiv();
    OP_CHECK_IF(coreNum <= 0, OP_LOGE(context, "coreNum is invalid"), return ge::GRAPH_FAILED);
    ubSize = 0;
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

static inline bool MulOverflow(int64_t a, int64_t b, int64_t& out)
{
    if (a == 0 || b == 0) {
        out = 0;
        return false;
    }
    if (a > static_cast<int64_t>(0x7fffffffffffffffLL) / b) {
        return true;
    }
    out = a * b;
    return false;
}

static ge::graphStatus GetShapeAttrsInfo(gert::TilingContext* context, int64_t& outer, int64_t& reduce,
                                         int64_t& inner, ge::DataType& dataType)
{
    auto inputShapePtr = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputShapePtr);
    const gert::Shape& shape = inputShapePtr->GetStorageShape();

    auto inputDesc = context->GetInputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputDesc);
    dataType = inputDesc->GetDataType();
    OP_CHECK_IF(dataType != ge::DT_FLOAT16 && dataType != ge::DT_FLOAT && dataType != ge::DT_BF16,
                OP_LOGE(context, "Softmax: unsupported input dtype %d", static_cast<int>(dataType)),
                return ge::GRAPH_FAILED);

    const size_t rank = shape.GetDimNum();
    if (rank == 0) {
        // 标量按 1 个元素的 slice 处理，softmax 结果为 1
        outer = 1;
        reduce = 1;
        inner = 1;
        return ge::GRAPH_SUCCESS;
    }

    auto attrs = context->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context, attrs);
    const int64_t* dimPtr = attrs->GetAttrPointer<int64_t>(0);
    int64_t dim = (dimPtr == nullptr) ? -1 : *dimPtr;
    if (dim < 0) {
        dim += static_cast<int64_t>(rank);
    }
    OP_CHECK_IF(dim < 0 || dim >= static_cast<int64_t>(rank),
                OP_LOGE(context, "Softmax: dim out of range, rank=%zu", rank), return ge::GRAPH_FAILED);

    int64_t outerTmp = 1;
    int64_t reduceTmp = 1;
    int64_t innerTmp = 1;
    for (size_t i = 0; i < rank; ++i) {
        const int64_t d = shape.GetDim(i);
        OP_CHECK_IF(d < 0, OP_LOGE(context, "Softmax: negative dim size"), return ge::GRAPH_FAILED);
        int64_t mul = 0;
        if (static_cast<int64_t>(i) < dim) {
            OP_CHECK_IF(MulOverflow(outerTmp, d, mul), OP_LOGE(context, "Softmax: outer overflow"),
                        return ge::GRAPH_FAILED);
            outerTmp = mul;
        } else if (static_cast<int64_t>(i) == dim) {
            reduceTmp = d;
        } else {
            OP_CHECK_IF(MulOverflow(innerTmp, d, mul), OP_LOGE(context, "Softmax: inner overflow"),
                        return ge::GRAPH_FAILED);
            innerTmp = mul;
        }
    }
    outer = outerTmp;
    reduce = reduceTmp;
    inner = innerTmp;
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus SoftmaxTilingFunc(gert::TilingContext* context)
{
    uint64_t ubSize = 0;
    int64_t coreNum = 0;
    OP_CHECK_IF(GetPlatformInfo(context, ubSize, coreNum) != ge::GRAPH_SUCCESS,
                OP_LOGE(context, "GetPlatformInfo error"), return ge::GRAPH_FAILED);
    OP_CHECK_IF(GetWorkspaceSize(context) != ge::GRAPH_SUCCESS, OP_LOGE(context, "GetWorkspaceSize error"),
                return ge::GRAPH_FAILED);

    int64_t outer = 0;
    int64_t reduce = 0;
    int64_t inner = 0;
    ge::DataType dataType = ge::DT_FLOAT;
    OP_CHECK_IF(GetShapeAttrsInfo(context, outer, reduce, inner, dataType) != ge::GRAPH_SUCCESS,
                OP_LOGE(context, "GetShapeAttrsInfo error"), return ge::GRAPH_FAILED);

    SoftmaxTilingData* tiling = context->GetTilingData<SoftmaxTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);

    const int64_t typeSize = static_cast<int64_t>(ge::GetSizeByDataType(dataType));
    const int64_t ubBytes = static_cast<int64_t>(ubSize);
    int64_t outerReduce = 0;
    int64_t totalNum = 0;
    OP_CHECK_IF(MulOverflow(outer, reduce, outerReduce) || MulOverflow(outerReduce, inner, totalNum),
                OP_LOGE(context, "Softmax: total overflow"), return ge::GRAPH_FAILED);

    tiling->totalNum = totalNum;
    tiling->outer = outer;
    tiling->reduce = reduce;
    tiling->inner = inner;
    tiling->rowsPerCore = 0;
    tiling->itemsPerCore = 0;
    tiling->innerBlock = 0;
    tiling->blocksPerOuter = 0;
    tiling->tileElems = 0;
    tiling->lastAxis = 0;
    tiling->fullLoad = 0;
    tiling->smallR = 0;
    tiling->rowTile = 1;
    tiling->chunkRows = 0;
    tiling->chunkPitch = 0;
    tiling->blockFactor = 1;
    tiling->ubFactor = 0;

    // 空 tensor：直接返回，kernel 不做任何事
    if (totalNum == 0) {
        tiling->lastAxis = 1;
        tiling->blockFactor = 0;
        context->SetBlockDim(1);
        uint32_t schMode = (dataType == ge::DT_FLOAT16) ? SOFTMAX_TPL_SCH_MODE_0
                          : (dataType == ge::DT_FLOAT)   ? SOFTMAX_TPL_SCH_MODE_1
                                                         : SOFTMAX_TPL_SCH_MODE_2;
        context->SetTilingKey(GET_TPL_TILING_KEY(schMode));
        return ge::GRAPH_SUCCESS;
    }

    if (inner == 1) {
        // ---------------- last-axis ----------------
        tiling->lastAxis = 1;
        // reduce == 2 时逐行做标量 ReduceMax/ReduceSum 的固定开销远大于计算量，
        // 对行数足够多的场景改用成组向量化路径（tileElems 表示每次处理的行数）。
        if (reduce == 2 && outer >= 4096) {
            const int64_t perElemBytes = (typeSize == 4) ? 24 : 20;
            const int64_t avail = (ubBytes > LAST_AXIS_RESERVED) ? (ubBytes - LAST_AXIS_RESERVED) : (ubBytes / 2);
            int64_t rowsPerTile = FloorAlign(FloorDiv(avail, perElemBytes * reduce), UB_ALIGN_ELEMS);
            if (rowsPerTile < UB_ALIGN_ELEMS) {
                rowsPerTile = UB_ALIGN_ELEMS;
            }
            tiling->smallR = 1;
            tiling->tileElems = rowsPerTile;
            tiling->fullLoad = 1;
            tiling->ubFactor = rowsPerTile;
        } else {
            const int64_t avail = (ubBytes > LAST_AXIS_RESERVED) ? (ubBytes - LAST_AXIS_RESERVED) : (ubBytes / 2);
            int64_t tileElems = FloorAlign(FloorDiv(avail, 2 * typeSize + 4), UB_ALIGN_ELEMS);
            if (tileElems < UB_ALIGN_ELEMS) {
                tileElems = UB_ALIGN_ELEMS;
            }
            if (tileElems > MAX_TILE_ELEMS) {
                tileElems = MAX_TILE_ELEMS;
            }
            tiling->tileElems = tileElems;
            tiling->fullLoad = (reduce <= tileElems) ? 1 : 0;
            tiling->ubFactor = tileElems;
            // reduce 很小时逐行做标量归约的固定开销占比过高：改为一次成组处理多行，
            // 把每行的 V_S 同步与 DataCopyPad 都摊薄到一组之内。
            if (reduce <= LAST_CHUNK_MAX_REDUCE && reduce <= tileElems && outer >= 1024) {
                const int64_t pitch = CeilAlign(reduce, UB_ALIGN_ELEMS);
                int64_t chunkRows = LAST_CHUNK_ROWS;
                // 每组需要 in/out 两个 T 缓冲 + 一个 float 缓冲，各 chunkRows*pitch 个元素
                while (chunkRows > 1 && chunkRows * pitch * 16 + 20480 > ubBytes) {
                    chunkRows /= 2;
                }
                tiling->chunkRows = chunkRows;
                tiling->chunkPitch = pitch;
            }
        }

        int64_t rowsPerCore = CeilDiv(outer, coreNum);
        if (rowsPerCore < 1) {
            rowsPerCore = 1;
        }
        int64_t usedCore = CeilDiv(outer, rowsPerCore);
        if (usedCore > coreNum) {
            usedCore = coreNum;
        }
        tiling->rowsPerCore = rowsPerCore;
        tiling->blockFactor = rowsPerCore;
        context->SetBlockDim(static_cast<uint32_t>(usedCore));
    } else {
        // ---------------- 非 last-axis ----------------
        tiling->lastAxis = 0;
        const int64_t avail = (ubBytes > NONLAST_RESERVED) ? (ubBytes - NONLAST_RESERVED) : (ubBytes / 2);
        int64_t maxCols = FloorAlign(FloorDiv(avail, 16 + 2 * typeSize), UB_ALIGN_ELEMS);
        if (maxCols < UB_ALIGN_ELEMS) {
            maxCols = UB_ALIGN_ELEMS;
        }

        const int64_t targetItems = coreNum * TARGET_ITEMS_PER_CORE;
        int64_t blocksPerOuter = 1;
        if (outer < targetItems) {
            blocksPerOuter = CeilDiv(targetItems, outer);
            if (blocksPerOuter < 1) {
                blocksPerOuter = 1;
            }
        }
        int64_t innerBlock = CeilAlign(CeilDiv(inner, blocksPerOuter), UB_ALIGN_ELEMS);
        if (innerBlock > maxCols) {
            innerBlock = maxCols;
        }
        if (innerBlock < UB_ALIGN_ELEMS) {
            innerBlock = UB_ALIGN_ELEMS;
        }
        blocksPerOuter = CeilDiv(inner, innerBlock);

        int64_t items = 0;
        OP_CHECK_IF(MulOverflow(outer, blocksPerOuter, items), OP_LOGE(context, "Softmax: items overflow"),
                    return ge::GRAPH_FAILED);
        int64_t itemsPerCore = CeilDiv(items, coreNum);
        if (itemsPerCore < 1) {
            itemsPerCore = 1;
        }
        int64_t usedCore = CeilDiv(items, itemsPerCore);
        if (usedCore > coreNum) {
            usedCore = coreNum;
        }

        // rowTile：一次 DataCopyPad 成组搬入/搬出的行数。
        // 流式路径的 UB 占用 = 2 * rowTile 行 T（输入/输出）+ rowTile 行 float（块内计算）
        //                       + 5 组 float 列向量（M / S / Mnew / mTile / st）。
        int64_t rowTile = (reduce < ROW_TILE_TARGET) ? reduce : ROW_TILE_TARGET;
        const int64_t colVecBytes = innerBlock * 20; // max / sum / maxNew / mTile / st
        int64_t stageBudget = ubBytes - colVecBytes - NONLAST_RESERVED;
        if (stageBudget < 0) {
            stageBudget = 0;
        }
        const int64_t perRowStage = 2 * innerBlock * typeSize + innerBlock * 4;
        if (perRowStage > 0 && rowTile * perRowStage > stageBudget) {
            rowTile = stageBudget / perRowStage;
        }
        if (rowTile < 1) {
            rowTile = 1;
        }

        // 整列块驻留 UB：xAll + 行内暂存 + max/sum
        bool fullLoad = false;
        if (reduce <= MAX_TILE_ELEMS) {
            int64_t rt = rowTile;
            while (rt >= 1) {
                int64_t fullBytes = 0;
                if (MulOverflow(reduce, innerBlock, fullBytes)) {
                    break;
                }
                fullBytes = fullBytes * 4 + 2 * rt * innerBlock * typeSize + innerBlock * 8;
                if (fullBytes + NONLAST_RESERVED <= ubBytes) {
                    fullLoad = true;
                    rowTile = rt;
                    break;
                }
                rt /= 2;
            }
        }
        // 若放不下，再确认流式缓冲放得下（innerBlock 已按 maxCols 限制，这里只是双保险）
        OP_CHECK_IF(!fullLoad && 2 * rowTile * innerBlock * typeSize + colVecBytes + NONLAST_RESERVED > ubBytes,
                    OP_LOGE(context, "Softmax: UB insufficient for streaming buffers"), return ge::GRAPH_FAILED);

        tiling->innerBlock = innerBlock;
        tiling->blocksPerOuter = blocksPerOuter;
        tiling->itemsPerCore = itemsPerCore;
        tiling->fullLoad = fullLoad ? 1 : 0;
        tiling->blockFactor = itemsPerCore;
        tiling->ubFactor = innerBlock;
        tiling->tileElems = 0;
        tiling->rowTile = rowTile;
        context->SetBlockDim(static_cast<uint32_t>(usedCore));
    }

    uint32_t schMode = (dataType == ge::DT_FLOAT16) ? SOFTMAX_TPL_SCH_MODE_0
                      : (dataType == ge::DT_FLOAT)   ? SOFTMAX_TPL_SCH_MODE_1
                                                     : SOFTMAX_TPL_SCH_MODE_2;
    context->SetTilingKey(GET_TPL_TILING_KEY(schMode));
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForSoftmax([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

struct SoftmaxCompileInfo {};

IMPL_OP_OPTILING(Softmax).Tiling(SoftmaxTilingFunc).TilingParse<SoftmaxCompileInfo>(TilingParseForSoftmax);

} // namespace optiling
