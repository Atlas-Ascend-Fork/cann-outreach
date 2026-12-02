/**
 * @file add_custom_tiling.h
 * @brief add_custom 算子 TilingData 结构定义（Host 侧与 Kernel 侧共同引用）
 */
#ifndef ADD_CUSTOM_TILING_H
#define ADD_CUSTOM_TILING_H

#include <cstdint>
#include "register/tilingdata_base.h"

namespace optiling {

// 每 tile 的 half 元素数：1024 元素 = 2KB，双缓冲下 3 个 Queue 共约 12KB，满足 32KB UB 空间
constexpr uint32_t TILE_LENGTH = 1024;
// 对齐步长：16 个 half 元素 = 32B，保证各核数据片起始地址满足 DMA 32B 对齐
constexpr uint32_t ALIGN_ELEMS = 16;

BEGIN_TILING_DATA_DEF(TilingData)               // 注册一个 tiling 类，以 tiling 的名字作为入参
  TILING_DATA_FIELD_DEF(uint32_t, totalLength); // 总计算数据量（输入 x 的总元素数）
  TILING_DATA_FIELD_DEF(uint32_t, tileNum);     // 每个核上总计算数据分块个数
END_TILING_DATA_DEF;

// 注册算子 tiling data 类到对应的 AddCustom 算子
REGISTER_TILING_DATA_CLASS(AddCustom, TilingData)
} // namespace optiling

#endif // ADD_CUSTOM_TILING_H
