/**
 * @file    add_custom_tiling.cpp
 * @brief   add_custom 算子 Host 侧 Tiling 实现
 *
 * Tiling 策略：
 *  1. 输入为 2D ND 张量 [N2, N1]，按行优先顺序展平为一维处理；
 *  2. 将总元素个数 totalLength 写入 TilingData；
 *  3. 通过 SetSimdNumBlocks 指定参与计算的 SIMD（Vector）核数量；
 *  4. 具体的多核切分与 32 字节对齐在 Kernel 侧依据 GetBlockNum() 完成。
 */
#include <cstddef>
#include <cstdint>

#include "add_custom.h"
#include "add_custom_tiling.h"

namespace optiling {

/** 参与计算的 SIMD（Vector）核数量，可根据硬件 AI Core 规格调整 */
constexpr uint32_t NUM_BLOCKS = 8;

ge::graphStatus AddCustomTilingFunc(gert::TilingContext *context)
{
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }

    // 输入张量元素总数（N2 * N1）
    const uint32_t totalLength = static_cast<uint32_t>(
        context->GetInputShape(0)->GetOriginShape().GetShapeSize());

    // 设置参与计算的 SIMD 核数量
    context->SetSimdNumBlocks(NUM_BLOCKS);

    // 填充 Tiling 结构体
    AddCustomTilingData *tilingData = context->GetTilingData<AddCustomTilingData>();
    if (tilingData != nullptr) {
        tilingData->totalLength = totalLength;
    }

    // 本算子无需 workspace
    size_t *workspaceSizes = context->GetWorkspaceSizes(1);
    if (workspaceSizes != nullptr) {
        workspaceSizes[0] = 0;
    }

    return ge::GRAPH_SUCCESS;
}

}  // namespace optiling
