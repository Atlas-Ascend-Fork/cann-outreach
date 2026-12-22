/*!
 * \file silu_tiling.cpp
 * \brief Silu 算子 Tiling 实现
 */

#include "register/op_def_registry.h"
#include "op_common/log/log.h"
#include "op_common/op_host/util/math_util.h"
#include "op_common/op_host/util/platform_util.h"
#include "../op_kernel/silu_tiling_data.h"
#include "../op_kernel/silu_tiling_key.h"

namespace optiling {

using Ops::Base::CeilDiv;
using Ops::Base::CeilAlign;

const int64_t ALIGN_BYTES = 32;  // 32B 对齐粒度
// kernel 在 UB 上静态排布：x | y | 三块 fp32 scratch，单核 4096 个元素约占 80KB，
// 与 910B 的 192KB UB 留出余量；再多就得改 kernel 分块循环，这里先设上限卡住。
const int64_t MAX_BLOCK_ELEMS = 4096;
const int64_t MAX_BLOCK_NUM = 48;

static ge::graphStatus SiluTilingFunc(gert::TilingContext* context)
{
    auto inputDesc = context->GetInputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputDesc);
    auto dtype = inputDesc->GetDataType();
    OP_CHECK_IF(dtype != ge::DT_FLOAT16 && dtype != ge::DT_FLOAT, OP_LOGE(context, "unsupported dtype"),
                return ge::GRAPH_FAILED);

    const gert::StorageShape* xShape = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, xShape);
    int64_t totalNum = 1;
    for (size_t i = 0; i < xShape->GetStorageShape().GetDimNum(); i++) {
        totalNum *= xShape->GetStorageShape().GetDim(i);
    }
    OP_CHECK_IF(totalNum < 0, OP_LOGE(context, "negative shape"), return ge::GRAPH_FAILED);

    const int64_t typeSize = (dtype == ge::DT_FLOAT16) ? 2 : 4;
    const int64_t alignElems = ALIGN_BYTES / typeSize;

    // 16K 元素用 4 核最划算：再多核每核的数据量就小于搬运粒度，收益抵不过唤醒开销
    int64_t blockNum = 4;
    if (totalNum < blockNum) {
        blockNum = (totalNum > 0) ? totalNum : 1;
    }
    int64_t blockFactor = CeilAlign(CeilDiv(totalNum, blockNum), alignElems);
    if (blockFactor > MAX_BLOCK_ELEMS) {
        blockNum = CeilDiv(totalNum, MAX_BLOCK_ELEMS);
        if (blockNum > MAX_BLOCK_NUM) {
            blockNum = MAX_BLOCK_NUM;
        }
        blockFactor = CeilAlign(CeilDiv(totalNum, blockNum), alignElems);
    }
    if (blockFactor < alignElems) {
        blockFactor = alignElems;
    }
    // 单核一块放不下 UB 静态排布时直接报错，不把超限的 blockFactor 下发到 kernel
    OP_CHECK_IF(blockFactor > MAX_BLOCK_ELEMS, OP_LOGE(context, "shape too large for static UB layout"),
                return ge::GRAPH_FAILED);
    // kernel 的 UB 地址按 blockFactor 静态偏移，每核元素数必须是 32B 对齐的，
    // 否则 y/scratch 的 UB 起始地址不满足 32B 对齐要求
    OP_CHECK_IF(totalNum % alignElems != 0, OP_LOGE(context, "totalNum must be 32B aligned"),
                return ge::GRAPH_FAILED);
    int64_t usedBlockNum = (totalNum > 0) ? CeilDiv(totalNum, blockFactor) : 1;
    if (usedBlockNum < 1) {
        usedBlockNum = 1;
    }

    SiluTilingData* tiling = context->GetTilingData<SiluTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);
    tiling->totalNum = totalNum;
    tiling->blockFactor = blockFactor;
    context->GetRawTilingData()->SetDataSize(sizeof(SiluTilingData));

    context->SetBlockDim(static_cast<uint32_t>(usedBlockNum));
    size_t* currentWorkspace = context->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, currentWorkspace);
    currentWorkspace[0] = 0;

    context->SetTilingKey(dtype == ge::DT_FLOAT16 ? GET_TPL_TILING_KEY(SILU_TPL_SCH_MODE_0)
                                                  : GET_TPL_TILING_KEY(SILU_TPL_SCH_MODE_1));
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForSilu([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

struct SiluCompileInfo {};

IMPL_OP_OPTILING(Silu).Tiling(SiluTilingFunc).TilingParse<SiluCompileInfo>(TilingParseForSilu);

} // namespace optiling
