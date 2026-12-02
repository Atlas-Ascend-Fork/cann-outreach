/**
 * @file relu_tiling.h
 * @brief Relu 算子 Tiling 数据结构定义（Host 与 Kernel 共用）
 */
#ifndef RELU_TILING_H
#define RELU_TILING_H

#include "register/tilingdata_base.h"

BEGIN_TILING_DATA_DEF(ReluTilingData)
    TILING_DATA_FIELD(uint32_t, totalNum)      // 张量元素总数（4D shape 各维乘积）
    TILING_DATA_FIELD(uint32_t, usedCoreNum)   // 实际使用的 AI Core 数
    TILING_DATA_FIELD(uint32_t, blockLength)   // 每个核处理的基准元素数（最后一个核可能更少）
    TILING_DATA_FIELD(uint32_t, tileNum)       // 每个核内部的分片数
    TILING_DATA_FIELD(uint32_t, tileLength)    // 每个分片的元素数（REPEAT_LENGTH 的倍数）
    TILING_DATA_FIELD(uint32_t, tailLength)    // 最后一个分片的元素数
END_TILING_DATA_DEF

REGISTER_TILING_DATA_CLASS(Relu, ReluTilingData)

#endif // RELU_TILING_H
