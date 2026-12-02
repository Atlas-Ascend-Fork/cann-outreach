/*!
 * \file less_equal_tiling.cpp
 * \brief LessEqual operator tiling implementation
 */

#include "register/op_def_registry.h"
#include "op_common/op_host/util/math_util.h"
#include "op_common/op_host/util/platform_util.h"
#include "../op_kernel/less_equal_tiling_data.h"
#include "../op_kernel/less_equal_tiling_key.h"

namespace optiling {

using Ops::Base::CeilDiv;
using Ops::Base::CeilAlign;
using Ops::Base::FloorAlign;

constexpr uint32_t WS_SYS_SIZE = 0U;
constexpr int64_t TYPE_SIZE = 4;
constexpr int64_t BUFFER_NUM = 2;
constexpr int64_t ALIGN_NUM = 256;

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
    if (platformInfoPtr == nullptr) {
        return ge::GRAPH_FAILED;
    }
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfoPtr);
    coreNum = ascendcPlatform.GetCoreNumAiv();
    if (coreNum == 0) {
        return ge::GRAPH_FAILED;
    }
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    if (ubSize == 0) {
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus GetWorkspaceSize(gert::TilingContext* context)
{
    size_t* currentWorkspace = context->GetWorkspaceSizes(1);
    if (currentWorkspace == nullptr) {
        return ge::GRAPH_FAILED;
    }
    currentWorkspace[0] = WS_SYS_SIZE;
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus LessEqualTilingFunc(gert::TilingContext* context)
{
    uint64_t ubSize = 0;
    int64_t coreNum = 0;
    if (GetPlatformInfo(context, ubSize, coreNum) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    if (GetWorkspaceSize(context) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }

    LessEqualTilingData* tiling = context->GetTilingData<LessEqualTilingData>();
    if (tiling == nullptr) {
        return ge::GRAPH_FAILED;
    }

    // 1. Get input info: total element count and data type
    const gert::StorageShape* x1StorageShape = context->GetInputShape(0);
    if (x1StorageShape == nullptr) {
        return ge::GRAPH_FAILED;
    }
    auto inputDesc = context->GetInputDesc(0);
    if (inputDesc == nullptr) {
        return ge::GRAPH_FAILED;
    }

    const gert::Shape& x1Shape = x1StorageShape->GetStorageShape();
    int64_t totalNum = 1;
    for (size_t i = 0; i < x1Shape.GetDimNum(); ++i) {
        totalNum *= x1Shape.GetDim(i);
    }

    const bool isFp16 = (inputDesc->GetDataType() == ge::DT_FLOAT16) || (inputDesc->GetDataType() == ge::DT_BF16);
    const int64_t typeSize = isFp16 ? 2 : TYPE_SIZE;

    // 2. Multi-core split: blockFactor is the element count per block, aligned to 256
    int64_t blockFactor = CeilDiv(totalNum, coreNum);
    if (blockFactor <= 0) {
        blockFactor = 1;
    }
    blockFactor = CeilAlign(blockFactor, ALIGN_NUM);
    int64_t usedCoreNum = CeilDiv(totalNum, blockFactor);
    if (usedCoreNum <= 0) {
        usedCoreNum = 1;
    }

    // 3. UB split:
    //    x1/x2 with BUFFER_NUM copies, y with BUFFER_NUM copies (1Byte), compare mask 1/8 Byte,
    //    ones/yHalf with two half buffers; keep about 10% UB for framework temp buffers.
    const int64_t bytesPerElem = BUFFER_NUM * (2 * typeSize + 1) + 5;
    const int64_t usableUbSize = static_cast<int64_t>(ubSize) / 10 * 9;
    int64_t maxUbFactor = FloorAlign(usableUbSize / bytesPerElem, ALIGN_NUM);
    if (maxUbFactor < ALIGN_NUM) {
        maxUbFactor = ALIGN_NUM;
    }
    const int64_t ubFactor = blockFactor < maxUbFactor ? blockFactor : maxUbFactor;

    // 4. Fill tiling data
    tiling->totalNum = totalNum;
    tiling->blockFactor = blockFactor;
    tiling->ubFactor = ubFactor;

    context->SetBlockDim(usedCoreNum);

    // Select tilingKey by input dtype
    uint64_t tilingKey;
    if (isFp16) {
        tilingKey = GET_TPL_TILING_KEY(LESSEQUAL_TPL_SCH_MODE_0);
    } else {
        tilingKey = GET_TPL_TILING_KEY(LESSEQUAL_TPL_SCH_MODE_1);
    }
    context->SetTilingKey(tilingKey);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForLessEqual([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

struct LessEqualCompileInfo {};

IMPL_OP_OPTILING(LessEqual).Tiling(LessEqualTilingFunc).TilingParse<LessEqualCompileInfo>(TilingParseForLessEqual);

} // namespace optiling
