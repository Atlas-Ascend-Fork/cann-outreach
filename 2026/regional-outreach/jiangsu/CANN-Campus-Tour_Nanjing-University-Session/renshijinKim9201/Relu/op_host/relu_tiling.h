/**
 * @file relu_tiling.h
 * @brief Relu 算子 Host 侧与 Kernel 侧共享的 Tiling 数据结构与策略常量
 *
 * 说明：
 *   - 该头文件被 op_host/relu.cpp（Host 侧 Tiling）和 op_kernel/relu.cpp（Kernel 侧）同时包含，
 *     保证「Host 算出来的分核/分块参数」与「Kernel 实际执行的循环边界」完全一致。
 *   - 只依赖 <cstdint>，不引入任何 CANN 头文件，避免 Host 侧编译时找不到 Kernel 侧路径。
 */
#ifndef RELU_TILING_H
#define RELU_TILING_H

#include <cstdint>

// -----------------------------------------------------------------------------
// 编译期常量：Host 与 Kernel 共用
// -----------------------------------------------------------------------------

// 单次调度使用的 AI Core 数上限（910B 系列按 8 核调度，数据不够时自动缩核）
constexpr uint32_t RELU_MAX_CORE_NUM = 8;

// Double Buffer 深度：输入队列、输出队列各 2 块，实现搬运/计算流水
constexpr uint32_t RELU_BUFFER_NUM = 2;

// 数据类型字节数：float16 = 2 Byte
constexpr uint32_t RELU_DTYPE_BYTES = 2;

// DataCopyPad 的搬运粒度：32 Byte = 16 个 float16 元素
constexpr uint32_t RELU_UB_ALIGN_BYTES = 32;
constexpr uint32_t RELU_UB_ALIGN_NUM = RELU_UB_ALIGN_BYTES / RELU_DTYPE_BYTES;

// UB 占用上限：不超过 UB 容量的 3/4（分子 / 分母，避免浮点除法）
constexpr uint64_t RELU_UB_BUDGET_NUM = 3;
constexpr uint64_t RELU_UB_BUDGET_DEN = 4;

// 在 3/4 的预算内再预留一部分 UB，避免与框架内部占用、对齐填充冲突
constexpr uint64_t RELU_UB_RESERVED_BYTES = 8ULL * 1024ULL;

// -----------------------------------------------------------------------------
// Tiling 数据结构（POD，Host 填、Kernel 读，字段顺序不可随意调整）
// -----------------------------------------------------------------------------
struct ReluTilingData {
    uint32_t totalLength;  // 4 维 ND shape 按连续展平后的总元素个数
    uint32_t blockLength;  // 每核元素个数（向上取整，最后一个核只处理余量）
    uint32_t tileLength;   // 单次搬运/计算的元素个数（32B 对齐，由 UB 容量推算）
    uint32_t tileNum;      // 每核 tile 个数上限 = ceil(blockLength / tileLength)
};

#endif  // RELU_TILING_H
