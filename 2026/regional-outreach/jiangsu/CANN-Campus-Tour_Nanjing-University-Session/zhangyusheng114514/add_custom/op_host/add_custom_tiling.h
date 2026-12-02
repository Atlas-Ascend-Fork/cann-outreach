/**
 * @file add_custom_tiling.h
 * @brief Host 与 Kernel 共享的 Tiling 数据结构（z = x + y）。
 *
 * 该结构只包含定长整型字段，布局在 Host 和 Device 两侧完全一致，
 * 可以直接通过 GM 内存按字节拷贝，不依赖任何 STL 类型。
 */

#ifndef ADD_CUSTOM_TILING_H
#define ADD_CUSTOM_TILING_H

#include <cstdint>

struct AddCustomTilingData {
    /** 张量元素总数，即 N2 * N1。 */
    uint32_t totalLength;
    /** 每个 AI Core 负责的元素数，按 16 个 float16（32 Byte）向上对齐。 */
    uint32_t blockLength;
    /** 核内每个 tile 的元素数，按 16 个 float16 向上对齐。 */
    uint32_t tileLength;
    /** 实际使用的 AI Core 数，等于 Kernel Launch 的 blockDim。 */
    uint32_t blockNum;
    /** 每个核的理论循环次数，仅用于 Host 侧日志。 */
    uint32_t tileNum;
    /** 保留字段，便于后续扩展，当前固定为 0。 */
    uint32_t reserved;
};

static_assert(sizeof(AddCustomTilingData) == 6 * sizeof(uint32_t),
              "AddCustomTilingData must remain a compact POD shared by host and device");

#endif  // ADD_CUSTOM_TILING_H
