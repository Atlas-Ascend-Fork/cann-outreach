/*!
 * \file sqrt_tiling_data.h
 * \brief Sqrt tiling 下发数据（wisdom_qq 独立实现）
 *
 * 布局采用 8 字节对齐的紧凑形式：u64 + 2×u32 = 16 字节。
 * host 侧一次填充，kernel 侧据此还原本核负责的数据窗口。
 */

#ifndef _SQRT_TILING_DATA_H_
#define _SQRT_TILING_DATA_H_

struct SqrtTilingData {
    uint64_t numElems;  /* 张量元素总数（允许非粒度整数倍，尾块由 kernel 兜底） */
    uint32_t coreSpan;  /* 单核负责的连续元素跨度（按 64B 搬运粒度取整） */
    uint32_t tileSpan;  /* 单次 UB 往返的元素上限（按平台 UB 实际容量折算） */
};
#endif
