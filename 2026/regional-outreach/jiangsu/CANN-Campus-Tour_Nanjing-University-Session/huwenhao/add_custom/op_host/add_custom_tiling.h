/**
 * add_custom 算子 Tiling 参数定义
 *
 * Tiling 职责：
 *   1. 根据输入 shape [N2, N1] 计算元素总数 totalLength = N2 * N1；
 *   2. 结合单核 UB 容量与数据搬运粒度，确定单 tile 元素数 tileLength；
 *   3. 将 totalLength 与 tileLength 写入 tiling 参数区，供 Kernel 侧读取。
 *
 * tiling 参数区布局（uint64 对齐）：
 *   [0] totalLength —— 参与计算的元素总数
 *   [1] tileLength  —— 单 tile 元素数
 */

#ifndef ADD_CUSTOM_TILING_H
#define ADD_CUSTOM_TILING_H

#include "register/tilingdata.h"

namespace AddCustom {

// 单 tile 最大元素数（float16，2 字节/元素），与 Kernel 侧 UB 搬运上限保持一致
constexpr uint32_t ADD_CUSTOM_MAX_TILE_ELEMENTS = 190 * 1024 / 2;

/**
 * add_custom tiling 结构体。
 * 继承 TilingData 以获得 Host/Kernel 间参数序列化能力。
 */
struct AddCustomTiling {
    uint64_t totalLength; // 元素总数 N2 * N1
    uint64_t tileLength;  // 单 tile 元素数

    ADDCUSTOM_TILING_DATA(AddCustomTiling);
};

/**
 * 计算 tiling 参数。
 *
 * @param shape2D  输入 2 维 shape，shape2D[0] = N2，shape2D[1] = N1
 * @param tiling   输出 tiling 参数
 * @return true 表示 shape 合法并完成 tiling，false 表示 shape 非法
 */
bool AddCustomTilingCompute(const int64_t *shape2D, AddCustomTiling &tiling);

} // namespace AddCustom

#endif // ADD_CUSTOM_TILING_H