/**
 * gcd123_tiling.cpp
 * Gcd123 算子 Host 侧 Tiling 实现：
 *  1. 校验两个输入的 Shape 均为 4 维且满足 Broadcast 关系；
 *  2. 计算 Broadcast 后的输出 Shape 及 self / other 的广播步幅；
 *  3. 填充 TilingData 并设置 TilingKey / BlockDim / Workspace。
 */
#include "gcd123_tiling.h"

#include <algorithm>

#include "register/tilingdata.h"
#include "tiling/tiling_api.h"
#include "tiling/platform/platform.h"
#include "graph/utils/type_utils.h"
#include "log/log.h"

namespace optiling {

namespace {

// 核内一次向量处理的元素数，需与 op_kernel/gcd123.cpp 中 TILE_LENGTH 保持一致
constexpr uint32_t TILE_LENGTH = 128;
// 默认使用的 AI Core 数上限
constexpr uint32_t MAX_BLOCK_DIM = 8;
// Workspace 大小（本算子不需要额外 workspace，保留 0）
constexpr uint32_t WORKSPACE_SIZE = 0;

// 将 gert::Shape 拷贝为 4 维数组，要求已经是 4 维
bool CopyShape4D(const gert::Shape &shape, uint32_t out[4])
{
    if (shape.GetDimNum() != GCD123_DIM_NUM) {
        return false;
    }
    for (uint32_t i = 0; i < GCD123_DIM_NUM; ++i) {
        out[i] = static_cast<uint32_t>(shape.GetDim(i));
        if (out[i] == 0) {
            return false;
        }
    }
    return true;
}

// 计算 Broadcast 后的输出 Shape；不满足广播关系时返回 false
bool BroadcastShape(const uint32_t self[4], const uint32_t other[4], uint32_t out[4])
{
    for (uint32_t i = 0; i < GCD123_DIM_NUM; ++i) {
        if (self[i] == other[i]) {
            out[i] = self[i];
        } else if (self[i] == 1) {
            out[i] = other[i];
        } else if (other[i] == 1) {
            out[i] = self[i];
        } else {
            return false;
        }
    }
    return true;
}

// 广播展开后的步幅：广播维（原 Shape 为 1）步幅为 0，否则为右侧维度连乘积
void ComputeStride(const uint32_t shape[4], const uint32_t outShape[4], uint32_t stride[4])
{
    stride[3] = (shape[3] == 1) ? 0 : 1;
    stride[2] = (shape[2] == 1) ? 0 : stride[3] * outShape[3];
    stride[1] = (shape[1] == 1) ? 0 : stride[2] * outShape[2];
    stride[0] = (shape[0] == 1) ? 0 : stride[1] * outShape[1];
}

} // namespace

ge::graphStatus TilingFunc(gert::TilingContext *context)
{
    OP_LOGD("Gcd123", "Enter Gcd123TilingFunc.");

    const gert::StorageShape *selfShapePtr = context->GetInputShape(0);
    const gert::StorageShape *otherShapePtr = context->GetInputShape(1);
    if (selfShapePtr == nullptr || otherShapePtr == nullptr) {
        OP_LOGE("Gcd123", "Get input shape failed.");
        return ge::GRAPH_FAILED;
    }

    uint32_t selfShape[GCD123_DIM_NUM] = {0};
    uint32_t otherShape[GCD123_DIM_NUM] = {0};
    uint32_t outShape[GCD123_DIM_NUM] = {0};
    if (!CopyShape4D(selfShapePtr->GetOriginShape(), selfShape) ||
        !CopyShape4D(otherShapePtr->GetOriginShape(), otherShape)) {
        OP_LOGE("Gcd123", "Gcd123 requires 4D shapes like [N4, N3, N2, N1].");
        return ge::GRAPH_FAILED;
    }

    if (!BroadcastShape(selfShape, otherShape, outShape)) {
        OP_LOGE("Gcd123", "self and other are not broadcast compatible.");
        return ge::GRAPH_FAILED;
    }

    uint32_t selfStride[GCD123_DIM_NUM] = {0};
    uint32_t otherStride[GCD123_DIM_NUM] = {0};
    ComputeStride(selfShape, outShape, selfStride);
    ComputeStride(otherShape, outShape, otherStride);

    uint64_t totalLength = 1;
    for (uint32_t i = 0; i < GCD123_DIM_NUM; ++i) {
        totalLength *= outShape[i];
    }

    Gcd123TilingData tilingData;
    tilingData.set_totalLength(static_cast<uint32_t>(totalLength));
    for (uint32_t i = 0; i < GCD123_DIM_NUM; ++i) {
        tilingData.set_outShape(i, outShape[i]);
        tilingData.set_selfStride(i, selfStride[i]);
        tilingData.set_otherStride(i, otherStride[i]);
    }

    // 输出为连续写入，按 TILE_LENGTH 切片决定使用的核数
    uint32_t tileNum = static_cast<uint32_t>((totalLength + TILE_LENGTH - 1) / TILE_LENGTH);
    uint32_t blockDim = std::min(MAX_BLOCK_DIM, std::max(1U, tileNum));

    context->SetTilingKey(1);
    context->SetBlockDim(blockDim);

    tilingData.SaveToBuffer(context->GetRawTilingData()->GetData(),
                            context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tilingData.GetDataSize());

    size_t *workspaces = context->GetWorkspaceSizes(1);
    if (workspaces != nullptr) {
        workspaces[0] = WORKSPACE_SIZE;
    }

    OP_LOGD("Gcd123", "Tiling done, totalLength=%llu, blockDim=%u.",
            static_cast<unsigned long long>(totalLength), blockDim);
    return ge::GRAPH_SUCCESS;
}

} // namespace optiling
