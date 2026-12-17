/*!
 * \file leakyrelu_tiling.cpp
 * \brief Leakyrelu 算子 Tiling 实现
 */

#include "register/op_def_registry.h"
#include "op_common/log/log.h"
#include "op_common/op_host/util/math_util.h"
#include "op_common/op_host/util/platform_util.h"
#include "../op_kernel/leakyrelu_tiling_data.h"
#include "../op_kernel/leakyrelu_tiling_key.h"

namespace optiling {

using Ops::Base::CeilDiv;
using Ops::Base::CeilAlign;

constexpr uint32_t BLOCK_DIM = 8;       // 期望启动核数
constexpr int64_t UB_BLOCK_BYTES = 32;  // UB / GM 搬运的 32B 对齐粒度
constexpr int64_t TILE_LEN = 1024;      // 单次 UB 处理的基准元素数（再按 32B 对齐）
constexpr int64_t MAX_TOTAL_NUM = static_cast<int64_t>(0x7FFFFFFF);

static ge::graphStatus LeakyreluTilingFunc(gert::TilingContext* context)
{
    // 1. 按输入 dtype 选择模板实例：fp32 -> SCH_MODE_1，fp16/bf16 -> SCH_MODE_0
    auto inputDesc = context->GetInputDesc(0);
    if (inputDesc == nullptr) {
        OP_LOGE(context, "GetInputDesc(0) is nullptr");
        return ge::GRAPH_FAILED;
    }
    bool isHalf = (inputDesc->GetDataType() == ge::DT_FLOAT16 || inputDesc->GetDataType() == ge::DT_BF16);
    uint32_t schMode = isHalf ? LEAKYRELU_TPL_SCH_MODE_0 : LEAKYRELU_TPL_SCH_MODE_1;
    ASCENDC_TPL_SEL_PARAM(context, schMode);

    // 2. 读取属性 negative_slope（float，必选），后续经 tilingData 下发到 kernel 侧
    float negativeSlope = 0.01f;  // 与 torch.nn.functional.leaky_relu 默认值一致
    auto attrs = context->GetAttrs();
    if (attrs != nullptr) {
        const float* slopePtr = attrs->GetAttrPointer<float>(0);
        if (slopePtr != nullptr) {
            negativeSlope = *slopePtr;
        }
    }

    // 3. 输入 shape 逐维相乘得到总元素数：全程 int64 累加，并做范围/动态维校验
    LeakyreluTilingData* tiling = context->GetTilingData<LeakyreluTilingData>();
    const gert::StorageShape* xShape = context->GetInputShape(0);
    if (tiling == nullptr || xShape == nullptr) {
        OP_LOGE(context, "tiling or input shape is nullptr");
        return ge::GRAPH_FAILED;
    }
    int64_t totalNum = 1;
    for (size_t i = 0; i < xShape->GetStorageShape().GetDimNum(); i++) {
        int64_t dim = xShape->GetStorageShape().GetDim(i);
        if (dim < 0) {
            OP_LOGE(context, "dynamic dim is not supported, dim[%zu] = %ld", i, dim);
            return ge::GRAPH_FAILED;
        }
        totalNum *= dim;
        if (totalNum < 0 || totalNum > MAX_TOTAL_NUM) {
            OP_LOGE(context, "totalNum overflow: %ld", totalNum);
            return ge::GRAPH_FAILED;
        }
    }
    if (totalNum <= 0) {
        OP_LOGE(context, "totalNum is 0");
        return ge::GRAPH_FAILED;
    }

    // 4. 32B 对齐粒度：fp32 -> 8 元素，fp16/bf16 -> 16 元素
    int64_t typeSize = isHalf ? 2 : 4;
    int64_t alignNum = UB_BLOCK_BYTES / typeSize;
    if (alignNum < 1) {
        alignNum = 1;
    }

    // 5. 分核：blockFactor 按 32B 向上对齐，再用对齐后的 blockFactor 反推实际核数，
    //    保证 lastBlockLength ∈ (0, blockFactor]，且各核元素数之和恰好等于 totalNum
    int64_t blockNum = static_cast<int64_t>(BLOCK_DIM);
    if (blockNum > totalNum) {
        blockNum = totalNum;
    }
    if (blockNum < 1) {
        blockNum = 1;
    }
    int64_t blockFactor = CeilAlign(CeilDiv(totalNum, blockNum), alignNum);
    if (blockFactor < alignNum) {
        blockFactor = alignNum;
    }
    blockNum = CeilDiv(totalNum, blockFactor);
    int64_t lastBlockLength = totalNum - blockFactor * (blockNum - 1);
    if (lastBlockLength <= 0 || lastBlockLength > blockFactor) {
        OP_LOGE(context, "invalid lastBlockLength: %ld", lastBlockLength);
        return ge::GRAPH_FAILED;
    }

    // 6. 单次 UB 处理元素数：取基准值并按 32B 对齐，且不超过每核长度
    int64_t ubFactor = CeilAlign(TILE_LEN, alignNum);
    if (ubFactor > blockFactor) {
        ubFactor = blockFactor;
    }
    if (ubFactor < alignNum) {
        ubFactor = alignNum;
    }

    tiling->totalNum = totalNum;
    tiling->blockFactor = blockFactor;
    tiling->ubFactor = ubFactor;
    tiling->lastBlockLength = lastBlockLength;
    tiling->negativeSlope = negativeSlope;
    context->GetRawTilingData()->SetDataSize(sizeof(LeakyreluTilingData));

    // 7. 配置启动核数与 workspace 大小
    context->SetBlockDim(static_cast<uint32_t>(blockNum));

    size_t* currentWorkspace = context->GetWorkspaceSizes(1);
    if (currentWorkspace == nullptr) {
        OP_LOGE(context, "GetWorkspaceSizes(1) is nullptr");
        return ge::GRAPH_FAILED;
    }
    currentWorkspace[0] = 0;
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForLeakyrelu([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

struct LeakyreluCompileInfo {};

IMPL_OP_OPTILING(Leakyrelu).Tiling(LeakyreluTilingFunc).TilingParse<LeakyreluCompileInfo>(TilingParseForLeakyrelu);

} // namespace optiling
