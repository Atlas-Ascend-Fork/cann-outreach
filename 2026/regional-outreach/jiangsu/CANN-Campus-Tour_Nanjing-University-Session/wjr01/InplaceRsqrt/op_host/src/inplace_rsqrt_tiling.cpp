/**
 * @file inplace_rsqrt_tiling.cpp
 * @brief InplaceRsqrt 的 Host 侧 Tiling 实现。
 *
 * 逐元素算子，Tiling 只做两件事：
 *   1) 由输入 4 维形状累乘得到元素总数 totalCount；
 *   2) 按可用 AI Core 数（blockDim）均分到 blockLen，供 Kernel 逐核处理。
 */
#include "tiling/platform.h"

#include <cstdint>

#include "common.h"
#include "inplace_rsqrt_tiling.h"

namespace ge {

/**
 * Tiling 入口：由框架在任务下发前调用。
 * @param context Tiling 上下文（提供输入描述与 Tiling 数据区）
 * @return ge::SUCCESS 表示成功
 */
TError InplaceRsqrtTiling(TilingContext *context)
{
    auto *tiling = context->GetTempTilingData<inplace_rsqrt::InplaceRsqrtTilingData>();

    // --- 1) 元素总数：输入（0 号输入 self）形状各维累乘 ---
    const auto *inputDesc = context->GetInputDesc(0);
    const Shape &shape = inputDesc->GetShape();

    uint64_t totalCount = 1;
    for (uint32_t d = 0; d < shape.GetDimCount(); ++d) {
        totalCount *= static_cast<uint64_t>(shape.GetDim(d));
    }
    tiling->totalCount = totalCount;

    // --- 2) 按 AI Core 数切分 ---
    uint32_t coreNum = context->GetBlockDim();  // 当前可使用的 AI Core 数量
    if (coreNum == 0) {
        coreNum = 1;
    }
    tiling->blockDim = coreNum;
    tiling->blockLen = static_cast<uint32_t>((totalCount + coreNum - 1) / coreNum);

    return ge::SUCCESS;
}

}  // namespace ge
