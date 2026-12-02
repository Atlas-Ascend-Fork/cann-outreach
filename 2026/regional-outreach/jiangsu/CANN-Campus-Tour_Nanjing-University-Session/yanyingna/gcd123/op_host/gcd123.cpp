#include <vector>
#include <numeric>
#include <algorithm>

#include "register/op_def_registry.h"
#include "register/op_impl_registry.h"
#include "ops/op_utils.h"
#include "common/utils/shape_utils.h"
#include "log/log.h"
#include "error/error_codes.h"
#include "host/tiling/gcd123_tiling.h"

using namespace std;

namespace optiling {

// 计算两个 4 维 shape 广播后的 shape
static bool BroadcastShape(const std::vector<int64_t> &selfShape, const std::vector<int64_t> &otherShape,
    std::vector<int64_t> &outShape)
{
    if (selfShape.size() != 4 || otherShape.size() != 4) {
        LOG_E("gcd123 input dims must be 4.");
        return false;
    }
    outShape.resize(4);
    for (size_t i = 0; i < 4; i++) {
        if (selfShape[i] == otherShape[i]) {
            outShape[i] = selfShape[i];
        } else if (selfShape[i] == 1) {
            outShape[i] = otherShape[i];
        } else if (otherShape[i] == 1) {
            outShape[i] = selfShape[i];
        } else {
            LOG_E("gcd123 shapes are not broadcastable.");
            return false;
        }
    }
    return true;
}

static ge::graphStatus TilingForGcd123(gert::TilingContext *context)
{
    auto shapeSelf = context->GetInputShape(0);
    auto shapeOther = context->GetInputShape(1);
    auto shapeOut = context->GetOutputShape(0);
    if (shapeSelf == nullptr || shapeOther == nullptr || shapeOut == nullptr) {
        LOG_E("gcd123 tiling fail to get input/output shape.");
        return ge::GRAPH_FAILED;
    }

    std::vector<int64_t> selfDims(shapeSelf->GetStorageShape().GetDims(),
        shapeSelf->GetStorageShape().GetDims() + shapeSelf->GetStorageShape().GetDimNum());
    std::vector<int64_t> otherDims(shapeOther->GetStorageShape().GetDims(),
        shapeOther->GetStorageShape().GetDims() + shapeOther->GetStorageShape().GetDimNum());

    std::vector<int64_t> outDims;
    if (!BroadcastShape(selfDims, otherDims, outDims)) {
        return ge::GRAPH_FAILED;
    }
    shapeOut->SetOriginShape(gert::Shape(outDims));
    shapeOut->SetStorageShape(gert::Shape(outDims));

    Gcd123TilingData *tiling = context->GetTilingData<Gcd123TilingData>();
    if (tiling == nullptr) {
        LOG_E("gcd123 tiling data is null.");
        return ge::GRAPH_FAILED;
    }

    int64_t totalNum = std::accumulate(outDims.begin(), outDims.end(), 1LL, std::multiplies<int64_t>());
    // 使用最大可用核数，单核最少处理 1 个元素
    int64_t blockDim = static_cast<int64_t>(context->GetComputeNodeInfo()->GetCoreNum().aicoreNum);
    if (blockDim <= 0) {
        blockDim = 1;
    }
    blockDim = std::min(blockDim, totalNum);
    int64_t blockLength = (totalNum + blockDim - 1) / blockDim;

    // tileLength 按 8 对齐（fp16 = 2 bytes，按 16B 对齐安全）
    int64_t tileLength = 8192;
    int64_t tileNum = (blockLength + tileLength - 1) / tileLength;

    tiling->set_totalNum(static_cast<uint32_t>(totalNum));
    tiling->set_selfDimNum(4);
    tiling->set_otherDimNum(4);
    tiling->set_selfShape0(static_cast<uint32_t>(selfDims[0]));
    tiling->set_selfShape1(static_cast<uint32_t>(selfDims[1]));
    tiling->set_selfShape2(static_cast<uint32_t>(selfDims[2]));
    tiling->set_selfShape3(static_cast<uint32_t>(selfDims[3]));
    tiling->set_otherShape0(static_cast<uint32_t>(otherDims[0]));
    tiling->set_otherShape1(static_cast<uint32_t>(otherDims[1]));
    tiling->set_otherShape2(static_cast<uint32_t>(otherDims[2]));
    tiling->set_otherShape3(static_cast<uint32_t>(otherDims[3]));
    tiling->set_outShape0(static_cast<uint32_t>(outDims[0]));
    tiling->set_outShape1(static_cast<uint32_t>(outDims[1]));
    tiling->set_outShape2(static_cast<uint32_t>(outDims[2]));
    tiling->set_outShape3(static_cast<uint32_t>(outDims[3]));
    tiling->set_blockLength(static_cast<uint32_t>(blockLength));
    tiling->set_tileLength(static_cast<uint32_t>(tileLength));
    tiling->set_blockNum(static_cast<uint32_t>(blockDim));

    context->SetBlockDim(static_cast<uint32_t>(blockDim));
    context->SetTilingKey(0);

    // 输入 self / other，输出 out，各占 workspace 0
    size_t usrSize = 0;
    context->SetWorkspaceSizes(usrSize);

    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(Gcd123)
    .Tiling(TilingForGcd123)
    .TilingImplRegistryPlaceHolder();

} // namespace optiling
