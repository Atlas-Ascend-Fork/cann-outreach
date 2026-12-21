#include "add_custom_tiling.h"
#include "register/op_kernel.h"
#include "acl/acl_base.h"

using namespace Register;
using namespace Ge;

namespace add_custom {

// Tiling 函数实现
static ge::graphStatus AddCustomTilingFunc(gert::TilingContext *context)
{
    AddCustomTilingInfo *tiling = reinterpret_cast<AddCustomTilingInfo *>(
        context->GetTilingData());

    if (tiling == nullptr) {
        return ge::GRAPH_FAILED;
    }

    const gert::Shape *xShape = context->GetInputShape(0)->GetOriginShape();
    if (xShape->GetDimNum() != 2) {
        return ge::GRAPH_FAILED;
    }

    uint64_t N2 = xShape->GetDim(0);
    uint64_t N1 = xShape->GetDim(1);

    tiling->N2 = N2;
    tiling->N1 = N1;

    uint32_t singleCoreSize = TILE_BLOCK_FACTOR * UB_BLOCK_SIZE;
    uint64_t totalSize = N2 * N1;

    uint32_t totalRepeatTime = static_cast<uint32_t>(
        (totalSize + singleCoreSize - 1) / singleCoreSize);
    uint32_t realInputSize = static_cast<uint32_t>(
        (totalSize > singleCoreSize) ? singleCoreSize : totalSize);

    tiling->singleCoreSize = singleCoreSize;
    tiling->totalRepeatTime = totalRepeatTime;
    tiling->realInputSize = realInputSize;

    uint32_t coreNum = static_cast<uint32_t>(RtsGetCoreNum());
    if (coreNum == 0) {
        coreNum = 1;
    }
    if (totalRepeatTime > coreNum * MAX_REPEAT_PER_CORE) {
        totalRepeatTime = coreNum * MAX_REPEAT_PER_CORE;
    }

    tiling->totalRepeatTime = totalRepeatTime;
    tiling->coreNum = coreNum;

    context->SetBlockDim(tiling->coreNum);

    return ge::GRAPH_SUCCESS;
}

// 获取 Tiling 数据大小
static size_t AddCustomGetTilingSize()
{
    return sizeof(AddCustomTilingInfo);
}

} // namespace add_custom

REGISTER_OP_TILING(add_custom, add_custom::AddCustomTilingFunc);
REGISTER_OP_TILING_SIZE(add_custom, add_custom::AddCustomGetTilingSize);