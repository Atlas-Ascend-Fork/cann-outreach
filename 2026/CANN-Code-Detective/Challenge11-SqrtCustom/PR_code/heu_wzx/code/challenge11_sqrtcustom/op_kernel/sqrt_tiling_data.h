/*!
 * \file sqrt_tiling_data.h
 * \brief tiling data struct
 */

#ifndef _SQRT_TILING_DATA_H_
#define _SQRT_TILING_DATA_H_

struct SqrtTilingData {
    int64_t totalNum = 0;      // 输入总元素数量
    int64_t formerNum = 0;     // 大核（满载核）数量
    int64_t formerLength = 0;  // 大核每核处理的元素数量，同时作为各核起始偏移的步长
    int64_t tailLength = 0;    // 尾核处理的元素数量（0 表示无尾核）
    int64_t ubFactor = 0;      // 每次 UB 迭代处理的元素数量
};
#endif
