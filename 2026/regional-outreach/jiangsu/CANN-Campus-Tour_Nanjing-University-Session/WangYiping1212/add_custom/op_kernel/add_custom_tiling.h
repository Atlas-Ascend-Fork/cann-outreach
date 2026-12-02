/**
 * add_custom 算子工程
 * 共享 Tiling 数据结构定义文件
 * 由 Host 侧（op_host/add_custom.cpp）与核函数侧（op_kernel/add_custom.cpp）共同引用
 */
#ifndef ADD_CUSTOM_TILING_H
#define ADD_CUSTOM_TILING_H

#include <cstdint>

// 每块（tile）元素个数，Host 侧 tiling 切分与 kernel 侧搬运均使用该常量：
// 1024 个 float16 元素 = 2KB，且为 MTE2 搬运粒度 32B（16 个 float16）的整数倍
constexpr uint32_t ADD_CUSTOM_TILE_LENGTH = 1024;

struct AddCustomTilingData {
    uint32_t totalLength;    // x/y/z 的总元素个数（二维 shape [N2, N1] 时为 N2 * N1）
    uint32_t totalBlockNum;  // 总块数 = ceil(totalLength / ADD_CUSTOM_TILE_LENGTH)
    uint32_t localBlockNum;  // 每个核应处理的块数 = ceil(totalBlockNum / 核数)
};

#endif // ADD_CUSTOM_TILING_H
