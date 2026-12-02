/**
 * @file atanh_tiling.h
 * @brief atanh 算子 tiling 数据结构（host 与 kernel 共用）
 *
 * 算子规格：
 *   - 名称：Atanh
 *   - 输入：1 个，float16，ND，4 维 [N4, N3, N2, N1]
 *   - 输出：1 个，float16，ND，4 维 [N4, N3, N2, N1]（与输入一致）
 */
#pragma once

#include <cstdint>

// 每个 tile 处理的 fp16 元素个数。
// UB 预算：in/out 2 x 8192 x 2B + A/B 2 x 8192 x 4B + 常量 2 x 4B ≈ 96KB，
// 可满足 Ascend 910A(128KB) / 910B(192KB) / 310(256KB) 全系。
constexpr int32_t ATANH_TILE_LEN = 8192;

// 参与并行的 AIV 核数上限（块按 coreIdx 轮询分配）。
// 取 16：保证不超过任意在售芯片的实际 AIV 核数（310B=20、910A=24、910B=48）。
constexpr int32_t ATANH_MAX_CORE = 16;

struct AtanhTilingData {
  int32_t totalLen;   // 输入元素总数 N4*N3*N2*N1
  int32_t blockCount; // tile 总数 = ceil(totalLen / ATANH_TILE_LEN)
  int32_t blockLen;   // 每 tile 元素数（== ATANH_TILE_LEN，末块除外）
  int32_t blockDim;   // 并行核数 = min(blockCount, ATANH_MAX_CORE)
};
