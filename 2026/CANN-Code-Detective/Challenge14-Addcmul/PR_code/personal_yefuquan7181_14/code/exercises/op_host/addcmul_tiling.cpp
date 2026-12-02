/*!
 * \file addcmul_tiling.cpp
 * \brief Addcmul tiling implementation
 */

#include "register/op_def_registry.h"
#include "op_common/log/log.h"
#include "op_common/op_host/util/math_util.h"
#include "op_common/op_host/util/platform_util.h"
#include "../op_kernel/addcmul_tiling_data.h"
#include "../op_kernel/addcmul_tiling_key.h"

namespace optiling {

using Ops::Base::CeilDiv;
using Ops::Base::FloorAlign;

constexpr uint32_t WS_SYS_SIZE = 0U;
constexpr int64_t MIN_SPLIT_THRESHOLD = 1024;
// 每元素 UB 预算：3 入队 + 1 出队双缓冲 + float32 复合计算临时缓冲，取整偏保守
constexpr int64_t UB_BYTES_PER_ELEM = 40;
constexpr uint64_t ADDCMUL_UB_DIVISOR = 2;  // 只使用一半 UB，预留框架开销
constexpr float ADDCMUL_DEFAULT_VALUE = 1.0f;
// 对齐到 32B：float 为 8 个元素
constexpr int64_t ALIGN_ELEMS = 8;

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

static ge::graphStatus AddcmulTilingFunc(gert::TilingContext* context)
{
    uint64_t ubSize = 0;
    int64_t coreNum = 0;
    OP_CHECK_IF(GetPlatformInfo(context, ubSize, coreNum) != ge::GRAPH_SUCCESS,
                OP_LOGE(context, "GetPlatformInfo error"), return ge::GRAPH_FAILED);
    OP_CHECK_IF(GetWorkspaceSize(context) != ge::GRAPH_SUCCESS,
                OP_LOGE(context, "GetWorkspaceSize error"), return ge::GRAPH_FAILED);

    AddcmulTilingData* tiling = context->GetTilingData<AddcmulTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);

    // 1) dtype: decides the tiling key (and the element size)
    auto inputDesc = context->GetInputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputDesc);
    bool isFp16 = (inputDesc->GetDataType() == ge::DT_FLOAT16);

    // 2) scalar attribute value (index 0 in the IR prototype), default 1.0
    float value = ADDCMUL_DEFAULT_VALUE;
    const float* valuePtr = context->GetAttrs()->GetAttrPointer<float>(0);
    if (valuePtr != nullptr) {
        value = *valuePtr;
    }

    // 3) total element count from the first input shape (all tensors share it)
    int64_t totalNum = 0;
    const gert::StorageShape* inputShape = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputShape);
    const gert::Shape& storageShape = inputShape->GetStorageShape();
    if (storageShape.GetDimNum() != 0) {
        totalNum = storageShape.GetShapeSize();
    }

    // 4) empty tensor (e.g. shape [0, 4]): dispatch a zero-length tiling so the
    // kernel spins idle; never lift 0 elements to 1, otherwise the kernel would
    // read/write 1 element on buffers that own no storage (GM out of bounds).
    if (totalNum <= 0) {
        tiling->totalNum = 0;
        tiling->blockFactor = 0;
        tiling->ubFactor = 0;
        tiling->value = value;
        context->SetBlockDim(1);
        uint64_t emptyKey = isFp16 ? GET_TPL_TILING_KEY(ADDCMUL_TPL_SCH_MODE_0)
                                   : GET_TPL_TILING_KEY(ADDCMUL_TPL_SCH_MODE_1);
        context->SetTilingKey(emptyKey);
        return ge::GRAPH_SUCCESS;
    }

    // 5) multi-core split: at least MIN_SPLIT_THRESHOLD elements per core
    int64_t blockDim = coreNum;
    const int64_t needCores = CeilDiv(totalNum, MIN_SPLIT_THRESHOLD);
    if (blockDim > needCores) {
        blockDim = needCores;
    }
    if (blockDim < 1) {
        blockDim = 1;
    }
    const int64_t blockFactor = CeilDiv(totalNum, blockDim);

    // 6) UB tile length, 32B aligned, capped by per-core workload
    int64_t ubElems = static_cast<int64_t>(ubSize) / static_cast<int64_t>(ADDCMUL_UB_DIVISOR) / UB_BYTES_PER_ELEM;
    if (ubElems < 1) {
        ubElems = 1;
    }
    ubElems = FloorAlign(ubElems, ALIGN_ELEMS);
    if (ubElems < 1) {
        ubElems = 1;
    }
    if (ubElems > blockFactor) {
        ubElems = blockFactor;
    }

    tiling->totalNum = totalNum;
    tiling->blockFactor = blockFactor;
    tiling->ubFactor = ubElems;
    tiling->value = value;

    context->SetBlockDim(static_cast<uint32_t>(blockDim));

    // 7) tiling key by element type
    uint64_t tilingKey = isFp16 ? GET_TPL_TILING_KEY(ADDCMUL_TPL_SCH_MODE_0)
                                : GET_TPL_TILING_KEY(ADDCMUL_TPL_SCH_MODE_1);
    context->SetTilingKey(tilingKey);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForAddcmul([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

struct AddcmulCompileInfo {};

IMPL_OP_OPTILING(Addcmul).Tiling(AddcmulTilingFunc).TilingParse<AddcmulCompileInfo>(TilingParseForAddcmul);

} // namespace optiling
