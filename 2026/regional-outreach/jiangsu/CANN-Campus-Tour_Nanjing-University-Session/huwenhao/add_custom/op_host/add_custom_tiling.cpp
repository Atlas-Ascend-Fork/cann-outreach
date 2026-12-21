/**
 * add_custom 算子 Tiling 实现（Host 侧）
 *
 * 依据输入 shape [N2, N1] 计算：
 *   totalLength = N2 * N1
 *   tileLength  = min(ADD_CUSTOM_MAX_TILE_ELEMENTS, totalLength)
 * 并做合法性校验（维度数、元素总数非负且非零）。
 */

#include "add_custom_tiling.h"

#include <limits>
#include <cstdint>

namespace AddCustom {

bool AddCustomTilingCompute(const int64_t *shape2D, AddCustomTiling &tiling)
{
    if (shape2D == nullptr) {
        return false;
    }

    const int64_t n2 = shape2D[0];
    const int64_t n1 = shape2D[1];

    // 维度必须非负
    if (n2 < 0 || n1 < 0) {
        return false;
    }

    // 元素总数必须为正且可用 uint64 表示
    if (n1 == 0 || n2 == 0) {
        return false; // 本算子要求非空输入
    }
    if (n2 > std::numeric_limits<uint64_t>::max() / static_cast<uint64_t>(n1)) {
        return false; // 溢出保护
    }

    const uint64_t totalLength = static_cast<uint64_t>(n2) * static_cast<uint64_t>(n1);
    if (totalLength == 0) {
        return false;
    }

    // 单 tile 元素数：不超过 UB 单次搬运上限，也不超过总元素数
    uint64_t tileLength = ADD_CUSTOM_MAX_TILE_ELEMENTS;
    if (tileLength > totalLength) {
        tileLength = totalLength;
    }

    tiling.totalLength = totalLength;
    tiling.tileLength = tileLength;
    return true;
}

} // namespace AddCustom