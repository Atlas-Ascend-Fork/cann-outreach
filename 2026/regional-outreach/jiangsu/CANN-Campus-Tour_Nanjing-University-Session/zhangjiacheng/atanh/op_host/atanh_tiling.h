/**
 * atanh_tiling.h —— atanh 算子 Tiling 参数定义（Host/Kernel 共用）
 *
 * atanh 为逐元素（elementwise）算子，Kernel 侧按 256B 对齐做数据分块，
 * 这里只把单核处理的元素总数与分块粒度传递给 Kernel。
 */
#ifndef ATANH_TILING_H
#define ATANH_TILING_H

#include <cstdint>

namespace atanh {

// Kernel 侧单块（singleCore）最大处理的元素个数，需与 op_kernel/atanh.cpp 保持一致
static constexpr uint32_t ATANH_BLOCK_CAPACITY = 8192;

// 对齐后的单核单块元素个数（256B 对齐，half 类型即 128 个元素/块）
static constexpr uint32_t ATANH_SINGLE_CORE_CALC_COUNT = 128;

struct AtanhTiling {
    uint64_t reserved0;       // 对齐占位
    uint32_t total;             // 输入张量元素总数 = N4 * N3 * N2 * N1
    uint32_t reserved1;
    uint32_t blockCount;        // 本核处理的块数
    uint32_t calcCount;        // 单块计算元素个数
};

} // namespace atanh

#endif // ATANH_TILING_H
