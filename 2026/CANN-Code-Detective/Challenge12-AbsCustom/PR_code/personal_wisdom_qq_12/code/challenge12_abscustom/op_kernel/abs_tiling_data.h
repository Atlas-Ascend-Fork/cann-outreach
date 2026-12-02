/*!
 * \file abs_tiling_data.h
 * \brief Abs tiling 下发数据（wisdom_qq 独立实现）
 *
 * u64 + 2×u32 = 16 字节紧凑布局；host 填充一次，
 * kernel 按核号还原自己的连续数据窗口。
 */

#ifndef _ABS_TILING_DATA_H_
#define _ABS_TILING_DATA_H_

struct AbsTilingData {
    uint64_t numElems;  /* 元素总数 */
    uint32_t coreSpan;  /* 单核连续窗口长度（64B 粒度对齐） */
    uint32_t tileSpan;  /* 单次 UB 往返元素上限（按 UB 容量折算） */
};
#endif
