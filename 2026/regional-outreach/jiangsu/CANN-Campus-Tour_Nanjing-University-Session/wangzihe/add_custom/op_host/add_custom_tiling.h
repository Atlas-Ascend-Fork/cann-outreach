/**
 * @file add_custom_tiling.h
 * @brief add_custom 算子 Tiling 数据定义与注册
 *
 * Tiling 数据由 Host 侧计算后传递给 Kernel 侧，决定核函数的数据切分
 * 与运行配置：
 *   - totalLength : 总计算数据量（总元素个数）
 *   - tileNum     : 每个核上总计算数据分块个数
 */
#ifndef ADD_CUSTOM_TILING_H
#define ADD_CUSTOM_TILING_H

#include "register/tilingdata_base.h"

namespace optiling {
BEGIN_TILING_DATA_DEF(TilingData)               // 注册一个tiling的类，以tiling的名字作为入参
  TILING_DATA_FIELD_DEF(uint32_t, totalLength); // 添加tiling字段：总计算数据量
  TILING_DATA_FIELD_DEF(uint32_t, tileNum);     // 添加tiling字段：每个核上总计算数据分块个数
END_TILING_DATA_DEF;

// 注册算子tilingdata类到对应的AddCustom算子
REGISTER_TILING_DATA_CLASS(AddCustom, TilingData)
} // namespace optiling

#endif // ADD_CUSTOM_TILING_H
