/**
 * InplaceRsqrt 算子 Tiling 数据结构定义
 *
 * 注意：该头文件同时被 Host 侧（op_host）与 Kernel 侧（op_kernel）包含，
 * 结构体布局必须保持 Host / Device 一致，因此只使用定长 POD 字段，
 * 不引入任何 STL 或 Host 专有头文件。
 */
#pragma once

#include <cstdint>

// 算子 Shape 维度固定为 4：[N4, N3, N2, N1]
constexpr int32_t INPLACE_RSQRT_RANK = 4;

// 每个数据块的元素个数（float16 向量宽度的整数倍，便于向量化搬运与计算）
constexpr uint32_t INPLACE_RSQRT_DEFAULT_BLOCK_SIZE = 2048u;

struct InplaceRsqrtTilingData {
  uint32_t total{0};     // 张量元素总数 prod(N4,N3,N2,N1)
  uint32_t blockNum{0};  // 数据块个数 = ceil(total / blockSize)
  uint32_t blockSize{INPLACE_RSQRT_DEFAULT_BLOCK_SIZE};
  uint32_t shape[INPLACE_RSQRT_RANK] = {1, 1, 1, 1};  // 4 维 Shape，N1 为最内维
};
