/**
 * @file add_custom_tiling.h
 * @brief add_custom 算子 tiling 数据结构（标准 C++ 定义，host 侧与 kernel 侧共用）
 *
 * 注意：使用标准 C++ 语法定义 TilingData 时，该头文件必须放在算子工程的 op_kernel 目录下。
 */
#ifndef ADD_CUSTOM_TILING_H
#define ADD_CUSTOM_TILING_H

#include <cstdint>

class TilingData {
public:
    uint32_t totalLength; // 总计算元素个数（shape 各维乘积）
    uint32_t tileNum;     // 每个核切分的计算块个数
};

#endif // ADD_CUSTOM_TILING_H
