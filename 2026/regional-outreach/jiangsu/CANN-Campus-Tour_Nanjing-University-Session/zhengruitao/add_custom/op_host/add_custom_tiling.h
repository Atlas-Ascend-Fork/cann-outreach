/**
 * add_custom TilingData 定义（Host 与 Kernel 共享）
 *
 * 采用标准 C++ struct 定义，由 CANN 8.x 构建流程（npu_op_* 接口）在编译期
 * 关联 Host 侧 TilingFunc 与 Kernel 侧 GET_TILING_DATA 反序列化。
 *
 * 分块模型约束（与 op_host/add_custom.cpp、op_kernel/add_custom.cpp 保持一致）：
 *   totalLength = SIMD_NUM_BLOCKS(8) * TILE_NUM(8) * BUFFER_NUM(2) * TILE_LENGTH(128) * k
 * 即 totalLength 必须为 16384 的整数倍。
 */
#ifndef ADD_CUSTOM_TILING_H
#define ADD_CUSTOM_TILING_H

#include <cstdint>

struct AddCustomTilingData {
    uint32_t totalLength; // 总计算数据量（x/y 均为 2 维张量的元素总数）
    uint32_t tileNum;     // 每个核上总计算数据分块个数
};

#endif // ADD_CUSTOM_TILING_H
