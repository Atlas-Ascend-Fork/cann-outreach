/**
 * @file inplacersqrt_tiling.h
 * @brief InplaceRsqrt 算子 Tiling 数据结构与 Host/Kernel 共享常量。
 *
 * 本文件由 Host 侧 (inplacersqrt.cpp) 与 Kernel 侧 (op_kernel/inplacersqrt.cpp)
 * 共同引用: Host 侧在 Tiling 函数中计算各字段, 框架将其序列化后经
 * GET_TILING_DATA 传递到 Kernel 侧。
 */

#ifndef INPLACE_RSQRT_TILING_H
#define INPLACE_RSQRT_TILING_H

#include <cstdint>

namespace inplacersqrt {

/* ------------------------- Host/Kernel 共享 Tiling 常量 ------------------------- */

// AI Core 数量 (Vector Core)。
// Host 侧: context->SetSimdNumBlocks(NUM_BLOCKS);
// Kernel 侧通过 AscendC::GetBlockNum() 获取实际核数, 框架保证二者一致。
constexpr uint32_t NUM_BLOCKS = 8;

// 本地存储流水队列的缓冲份数 (双缓冲)。
// 每个 AI Core 内循环次数 = tileNum * BUFFER_NUM。
constexpr uint32_t BUFFER_NUM = 2;

// 16 位类型 (half) DataCopy 的字节对齐单位: 8 个 half 元素 = 16B。
// tileLength 必须为该值的整数倍。
constexpr uint32_t ALIGN_LEN = 8;

// 单个 tile 的目标元素数 (1024 个 half = 2KB), 不超过 Unified Buffer 容量。
// 当单核数据量较大时, 按该值尽量切分出最多的 tile。
constexpr uint32_t BASE_TILE_LEN = 1024;

}  // namespace inplacersqrt

/* ------------------------- TilingData: host 侧 tiling 计算结果 ------------------------- */
//
// 采用标准 C++ 结构体定义 (不使用 BEGIN_TILING_DATA_DEF 宏):
//   - Kernel 侧在入口函数中 REGISTER_TILING_DEFAULT(InplaceRsqrtTilingData) 注册;
//   - 通过 GET_TILING_DATA(tilingData, tiling) 解析。
// 注意: 结构体必须是可平凡拷贝的 POD, 字段顺序/类型需 Host/Kernel 两侧一致。
struct InplaceRsqrtTilingData {
    uint32_t totalLength;             // 输入张量总元素个数 (4 维展平)
    uint32_t tileNum;                 // 每个 AI Core 上的 tile 个数
    uint32_t tileLength;              // 每个 tile 的元素数 (ALIGN_LEN 整数倍, 且 <= BASE_TILE_LEN)
    uint32_t shape[4];                // 输入 shape [N4, N3, N2, N1] (校验/调试用)
};

#endif  // INPLACE_RSQRT_TILING_H
