/**
 * @file    add_custom_tiling.h
 * @brief   AddCustom 算子 tiling 数据结构定义（Host 与 Kernel 两侧共用）
 *
 * @note    包含本头文件之前：
 *          - Host 侧（op_host/*.cpp）需先包含 "register.h"
 *          - Kernel 侧（op_kernel/*.cpp）需先包含 "kernel_operator.h"
 *          两个框架头文件均提供 BEGIN_TILING_DATA_DEF / TILING_DATA_FIELD_DEF /
 *          END_TILING_DATA_DEF 宏定义。
 *
 * @note    字段定义顺序即 tiling 数据的内存布局顺序，Host 侧写入（SetValue）
 *          与 Kernel 侧读取必须保持一致；增删字段需两侧同步修改。
 */
#ifndef OP_HOST_ADD_CUSTOM_TILING_H_
#define OP_HOST_ADD_CUSTOM_TILING_H_

// AddCustom 算子 tiling 数据结构
BEGIN_TILING_DATA_DEF(AddCustomTilingData)
    TILING_DATA_FIELD_DEF(uint32_t, totalLength);  // 输入元素总个数（x shape 各维度乘积）
    TILING_DATA_FIELD_DEF(uint32_t, tileLength);   // 单次迭代（tile）处理的元素个数
END_TILING_DATA_DEF;

#endif  // OP_HOST_ADD_CUSTOM_TILING_H_
