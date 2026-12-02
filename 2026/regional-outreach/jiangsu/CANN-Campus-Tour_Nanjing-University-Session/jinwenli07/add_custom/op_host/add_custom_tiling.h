/**
 * @file    add_custom_tiling.h
 * @brief   add_custom 算子 tiling 结构体定义
 *
 * 该头文件被 Host 侧（add_custom_tiling.cpp / add_custom.cc）与
 * Kernel 侧（add_custom_kernel.cpp）共同包含，因此只依赖标准头文件，
 * 不引入任何平台相关类型，保证在 g++ 与 Ascend C 编译器下均可编译。
 */
#ifndef ADD_CUSTOM_TILING_H
#define ADD_CUSTOM_TILING_H

#include <cstdint>

namespace optiling {

// 每个数据块包含的元素个数。
// UB 按 32 字节（32B）对齐分配，float16 占 2 字节，故 32B / 2B = 16 个元素。
constexpr uint32_t BLOCK_LEN = 16;

// 每个数据块占用的字节数。
constexpr uint32_t BLOCK_SIZE = 32;

/**
 * @brief add_custom 算子的 tiling 信息
 *
 * Host 侧根据输入 Shape 计算并填充，Kernel 侧读取后按块处理。
 */
struct AddCustomTiling {
    uint32_t blockNum;         ///< 总块数 = ceil(totalSize / BLOCK_LEN)
    uint32_t blockLen;         ///< 每块元素个数（= BLOCK_LEN）
    uint32_t tailLen;          ///< 末块元素个数（整除时等于 BLOCK_LEN）
    uint32_t originalDataSize; ///< 张量总元素个数 = x.shape[0] * x.shape[1]
};

}  // namespace optiling

#endif  // ADD_CUSTOM_TILING_H
