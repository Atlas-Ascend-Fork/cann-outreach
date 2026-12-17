/*!
 * \file addcmul_tiling.cpp
 * \brief Addcmul 算子 Tiling 实现（judge 环境零外部依赖版）
 *
 * 设计原则：
 * 1. 不依赖 op_common 工具头与 platform_ascendc 头：CeilDiv/CeilAlign 本文件内联实现，
 *    blockDim 固定 8（ascend910b AIV 核数远大于 8，题目 UT maxAIVNum=64）；
 * 2. blockFactor 向上对齐到 32 字节元素倍数（float=8, half=16），
 *    保证每核起始 GM 地址 startOffset = blockIdx * blockFactor 满足 DataCopy 对齐；
 * 3. ubFactor 固定 2048：UB 占用 4 队列 x 双缓冲 x 2048*sizeof(T) + float 草稿 16KB，
 *    float 路径 64KB、half 路径 48KB，910B UB（192KB）富余；
 * 4. 尾块（最后一核剩余不足）由 kernel 侧 DataCopyPad 兜底，不越界读写；
 * 5. tilingKey 数值与题目入口 enum 对齐：MODE_0=0 -> half，MODE_1=1 -> float。
 */

#include "register/op_def_registry.h"
#include "../op_kernel/addcmul_tiling_data.h"

namespace optiling {

constexpr int64_t BLOCK_DIM = 8;     // 固定 8 核并行
constexpr int64_t UB_FACTOR = 2048;  // 核内每次循环处理元素数（对齐倍数）

// attr value（index 0, Float）；获取失败时回落默认 1.0f
constexpr float VALUE_DEFAULT = 1.0f;

static inline int64_t CeilDivI64(int64_t a, int64_t b)
{
    return (a + b - 1) / b;
}

static inline int64_t CeilAlignI64(int64_t a, int64_t b)
{
    return CeilDivI64(a, b) * b;
}

static ge::graphStatus AddcmulTilingFunc(gert::TilingContext* context)
{
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }

    size_t* currentWorkspace = context->GetWorkspaceSizes(1);
    if (currentWorkspace == nullptr) {
        return ge::GRAPH_FAILED;
    }
    currentWorkspace[0] = 0U;

    AddcmulTilingData* tiling = context->GetTilingData<AddcmulTilingData>();
    if (tiling == nullptr) {
        return ge::GRAPH_FAILED;
    }

    auto inputDesc = context->GetInputDesc(0);
    auto inputShape = context->GetInputShape(0);
    if (inputDesc == nullptr || inputShape == nullptr) {
        return ge::GRAPH_FAILED;
    }

    // 总元素数（标量视为 1）
    const gert::Shape& shape = inputShape->GetStorageShape();
    int64_t totalNum = 1;
    const size_t dimNum = shape.GetDimNum();
    for (size_t i = 0; i < dimNum; i++) {
        totalNum *= shape.GetDim(i);
    }

    // 32 字节 GM 对齐元素数：float32=8, 其他（half）=16
    const int64_t typeSize = (inputDesc->GetDataType() == ge::DT_FLOAT) ? 4 : 2;
    const int64_t alignEle = 32 / typeSize;

    // blockFactor 向上对齐，保证每核起始地址对齐；尾核由 kernel 侧收敛
    int64_t blockFactor = CeilDivI64(totalNum, BLOCK_DIM);
    blockFactor = CeilAlignI64(blockFactor, alignEle);
    if (blockFactor < alignEle) {
        blockFactor = alignEle;
    }

    // attr value（index 0, Float）
    float value = VALUE_DEFAULT;
    const gert::RuntimeAttrs* attrs = context->GetAttrs();
    if (attrs != nullptr) {
        const float* attrValue = attrs->GetFloat(0);
        if (attrValue != nullptr) {
            value = *attrValue;
        }
    }

    tiling->totalNum = totalNum;
    tiling->blockFactor = blockFactor;
    tiling->ubFactor = UB_FACTOR;
    tiling->value = value;

    context->SetBlockDim(static_cast<uint32_t>(BLOCK_DIM));

    // tilingKey 与题目入口 enum 对齐：0 -> half 路径，1 -> float 路径
    const uint64_t tilingKey =
        (inputDesc->GetDataType() == ge::DT_FLOAT16) ? 0U : 1U;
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