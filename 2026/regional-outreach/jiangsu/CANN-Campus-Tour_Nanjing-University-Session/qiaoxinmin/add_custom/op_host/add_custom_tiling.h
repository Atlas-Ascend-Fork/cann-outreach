/**
 * @file add_custom_tiling.h
 * @brief add_custom 算子的 Tiling 数据结构定义
 *
 * 该头文件定义 AddCustomTilingData 结构体，用于 Host 侧与 Kernel 侧
 * 传递分块参数。Host 侧在 Tiling 函数中填充该结构，通过 TILINDATA
 * 机制序列化后传递给 Kernel 侧读取。
 */
#ifndef ADD_CUSTOM_TILING_H
#define ADD_CUSTOM_TILING_H

#include "acl/acl.h"
#include "register/op_kernel.h"

namespace optiling {

/**
 * @struct AddCustomTilingData
 * @brief add_custom 算子的 Tiling 参数
 *
 * totalRow 和 totalCol 表示输入张量的形状 [N2, N1]，
 * 即 totalRow 为行数 N2，totalCol 为列数 N1。
 * 由于算子为逐元素加法且输入输出形状完全相同，无需额外的
 * 输入/输出偏移或 stride 参数。
 */
struct AddCustomTilingData {
    uint32_t totalRow;   ///< 行数 N2（张量第 0 维大小）
    uint32_t totalCol;   ///< 列数 N1（张量第 1 维大小）
};

/**
 * @brief 注册 Tiling 数据结构
 *
 * 通过 ASCENDC_TILING_DATA_REGISTER 宏将 AddCustomTilingData
 * 注册到算子编译框架中，使 Host 侧可序列化、Kernel 侧可反序列化。
 */
REGISTER_TILING_DATA_CLASS(AddCustom, AddCustomTilingData)

}  // namespace optiling

#endif  // ADD_CUSTOM_TILING_H