/**
 * @file add_custom_tiling.h
 * @brief add_custom 算子共享 TilingData 结构体定义。
 *
 * 该结构体由 Host 侧 TilingFunc 填充（调度/切分信息），
 * 经框架序列化后传入 Kernel 侧，Kernel 侧通过
 * REGISTER_TILING_DEFAULT + GET_TILING_DATA 读取。
 *
 * 本文件为 Host / Kernel 两侧共用，需随算子包一起参与编译，
 * 故放置在 op_kernel/ 下（KERNEL_DIR 整体打包进算子包），
 * Host 侧通过相对路径 #include 复用。
 */
#ifndef ADD_CUSTOM_TILING_H
#define ADD_CUSTOM_TILING_H

#include <cstdint>

/**
 * add_custom 算子 TilingData
 *
 * 采用标准 C++ 结构体定义方式（非宏定义方式）。
 * Kernel 侧入口需调用 REGISTER_TILING_DEFAULT(AddCustomTilingData)
 * 注册默认 TilingData 类型，再通过 GET_TILING_DATA 解析。
 */
struct AddCustomTilingData {
    uint32_t totalLength;  ///< 输入张量总元素数（shape 为 [N2, N1] 时即 N2 * N1）
    uint32_t tileLength;   ///< 单个数据块（tile）包含的元素数，主块大小
};

#endif  // ADD_CUSTOM_TILING_H
