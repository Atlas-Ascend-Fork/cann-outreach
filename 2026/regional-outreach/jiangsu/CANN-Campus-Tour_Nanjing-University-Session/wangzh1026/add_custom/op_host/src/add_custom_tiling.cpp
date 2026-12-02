/**
 * @file add_custom_tiling.cpp
 * @brief add_custom 算子 tiling 实现（Host 侧）
 *
 * 根据输入张量形状，将 2 维 float16 张量切分为若干 tile，
 * 并统计总元素数、tile 数与 tile 长度，随算子下发到 Kernel 侧。
 */
#include "add_custom_tiling.h"

#include <cstdint>

#include "tiling/tiling_base.h"
#include "tiling/tiling_common.h"

namespace optiling {

// 单个 tile 的长度：由 UB 容量（32KB）决定，float16 每元素 2 字节，即 16384 个元素
constexpr uint32_t TILE_LEN = 16384;
// 参与计算的 AI Core 数量（可按目标硬件核数调整）
constexpr uint32_t CORE_NUM = 20;

/**
 * @brief tiling 计算函数
 * @param tiling 输出：tiling 数据
 * @param x 输入 x 张量描述
 * @param y 输入 y 张量描述
 * @param z 输出 z 张量描述
 */
__aicore_tiling__ void AddCustomTiling(AddCustomTiling *tiling, const TensorDesc *x,
                                       const TensorDesc *y, const TensorDesc *z)
{
    // 总元素数（以输入 x 为准，x 与 y 形状一致）
    uint64_t totalElements = x->GetShapeSize();
    tiling->totalElements = static_cast<uint32_t>(totalElements);
    tiling->tileLen = TILE_LEN;
    // 向上取整得到 tile 总数
    tiling->totalBlockNum = static_cast<uint32_t>((totalElements + TILE_LEN - 1) / TILE_LEN);
    tiling->coreNum = CORE_NUM;
}

} // namespace optiling
