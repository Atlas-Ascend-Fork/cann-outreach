/**
 * @file add_custom_tiling.h
 * @brief add_custom 算子 Tiling 参数定义
 * 
 * 该文件定义了 add_custom 算子的 Tiling 参数结构体，用于在 Host 侧计算
 * 并向 Kernel 侧传递计算分块信息。
 */

#ifndef ADD_CUSTOM_TILING_H
#define ADD_CUSTOM_TILING_H

#include "register/tilingdata_base.h"

namespace optiling {

/**
 * @brief add_custom 算子 Tiling 参数结构体
 * 
 * 包含以下关键参数：
 * - totalElements: 输入张量的总元素数 (N1 * N2)
 * - coreNum: 参与计算的核数
 * - perCoreNum: 每核处理的元素数
 * - inputSize: 单核单次处理的输入大小（元素数）
 */
BEGIN_TILING_DATA_DEF(AddCustomTiling)
    TILING_DATA_FIELD_DEF(uint32_t, totalElements);   // 总元素数 N1 * N2
    TILING_DATA_FIELD_DEF(uint32_t, coreNum);         // 核数
    TILING_DATA_FIELD_DEF(uint32_t, perCoreNum);     // 每核处理元素数
    TILING_DATA_FIELD_DEF(uint32_t, inputSize);     // 单核单次处理大小
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(AddCustom, AddCustomTiling)

} // namespace optiling

#endif // ADD_CUSTOM_TILING_H