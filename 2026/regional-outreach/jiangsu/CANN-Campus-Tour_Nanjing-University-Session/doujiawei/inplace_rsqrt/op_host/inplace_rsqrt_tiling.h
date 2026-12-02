/**
 * InplaceRsqrt 算子 Tiling 数据结构
 *
 * 原位算子只有一个张量 self，输入与输出共用同一段 Global Memory。
 * Host 侧计算切分参数后填入该结构，传给 Kernel。
 */
#ifndef INPLACE_RSQRT_TILING_H
#define INPLACE_RSQRT_TILING_H

#include <cstdint>

struct InplaceRsqrtTilingData {
    uint32_t totalLength = 0;  // 元素总个数 = N4 * N3 * N2 * N1
    uint32_t numBlocks = 0;    // 启动的 AI Core 个数
    uint32_t blockLength = 0;  // 每个 AI Core 负责的元素个数
    uint32_t tileNum = 0;      // 每个 AI Core 内的 tile 数量
    uint32_t tileLength = 0;   // 单次 CopyIn 的元素个数（half 下需为 16 的倍数）
};

#endif  // INPLACE_RSQRT_TILING_H
