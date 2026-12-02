/*!
 * \file addcmul_tiling.cpp
 * \brief Addcmul 算子 Tiling 实现
 */

#include <limits>
#include "register/op_def_registry.h"
#include "op_common/log/log.h"
#include "op_common/op_host/util/math_util.h"
#include "op_common/op_host/util/platform_util.h"
#include "../op_kernel/addcmul_tiling_data.h"
#include "../op_kernel/addcmul_tiling_key.h"

namespace optiling {

constexpr uint32_t WS_SYS_SIZE = 0U;
constexpr int64_t MIN_SPLIT_THRESHOLD = 1024;
constexpr uint64_t UB_RESERVE = 8192;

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
    if (GetPlatformInfo(context, ubSize, coreNum) != ge::GRAPH_SUCCESS ||
        GetWorkspaceSize(context) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    auto inputDesc = context->GetInputDesc(0);
    auto inputShape = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputDesc);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputShape);
    const auto dtype = inputDesc->GetDataType();
    if (dtype != ge::DT_FLOAT && dtype != ge::DT_FLOAT16) {
        return ge::GRAPH_FAILED;
    }
    // 本题仅支持三个同形、同类型的 ND 张量，不进行广播。
    const auto& shape = inputShape->GetStorageShape();
    for (size_t i = 1; i < 3; ++i) {
        auto desc = context->GetInputDesc(i);
        auto other = context->GetInputShape(i);
        if (desc == nullptr || other == nullptr || desc->GetDataType() != dtype ||
            other->GetStorageShape().GetDimNum() != shape.GetDimNum()) {
            return ge::GRAPH_FAILED;
        }
        for (size_t d = 0; d < shape.GetDimNum(); ++d) {
            if (shape.GetDim(d) < 0 || shape.GetDim(d) != other->GetStorageShape().GetDim(d)) {
                return ge::GRAPH_FAILED;
            }
        }
    }
    const int64_t typeSize = dtype == ge::DT_FLOAT16 ? 2 : 4;
    const int64_t alignNum = 32 / typeSize;
    // GM 字节偏移及后续向上对齐必须均可由 int64_t 表示。
    const int64_t maxElements = std::numeric_limits<int64_t>::max() / typeSize - alignNum;
    int64_t total = 1;
    bool empty = false;
    for (size_t d = 0; d < shape.GetDimNum(); ++d) {
        empty = empty || shape.GetDim(d) == 0;
    }
    for (size_t d = 0; !empty && d < shape.GetDimNum(); ++d) {
        const int64_t dim = shape.GetDim(d);
        OP_CHECK_IF(dim < 0 || (dim != 0 && total > maxElements / dim),
            OP_LOGE(context, "input shape exceeds int64 GM address range"), return ge::GRAPH_FAILED);
        total *= dim;
    }
    if (empty) {
        total = 0;
    }
    auto attrs = context->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context, attrs);
    const float* value = attrs->GetAttrPointer<float>(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, value);
    auto tiling = context->GetTilingData<AddcmulTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);
    int64_t blocks = total / MIN_SPLIT_THRESHOLD + (total % MIN_SPLIT_THRESHOLD != 0);
    blocks = blocks < 1 ? 1 : (blocks > coreNum ? coreNum : blocks);
    int64_t perCore = total / blocks + (total % blocks != 0);
    perCore = ((perCore + alignNum - 1) / alignNum) * alignNum;
    perCore = perCore == 0 ? alignNum : perCore;
    blocks = total == 0 ? 1 : total / perCore + (total % perCore != 0);
    // 四条双缓冲队列；仅 float16 需要两个 float32 临时张量。
    if (ubSize <= UB_RESERVE) {
        return ge::GRAPH_FAILED;
    }
    const int64_t bytesPerElement = 8 * typeSize + (dtype == ge::DT_FLOAT16 ? 8 : 0);
    // DataCopyExtParams::blockLen 为 uint32_t 字节数，单 tile 需单独限幅。
    const uint64_t maxCopyElements = std::numeric_limits<uint32_t>::max() / typeSize;
    uint64_t capacity = (ubSize - UB_RESERVE) / bytesPerElement;
    capacity = capacity < maxCopyElements ? capacity : maxCopyElements;
    int64_t tile = static_cast<int64_t>(capacity);
    tile = (tile / alignNum) * alignNum;
    if (tile < alignNum) {
        return ge::GRAPH_FAILED;
    }
    tiling->totalNum = total;
    tiling->blockFactor = perCore;
    tiling->ubFactor = tile < perCore ? tile : perCore;
    tiling->value = *value;
    tiling->reserved = 0;
    context->SetBlockDim(static_cast<uint32_t>(blocks));
    const uint64_t tilingKey = dtype == ge::DT_FLOAT16
        ? GET_TPL_TILING_KEY(ADDCMUL_TPL_SCH_MODE_0)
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
