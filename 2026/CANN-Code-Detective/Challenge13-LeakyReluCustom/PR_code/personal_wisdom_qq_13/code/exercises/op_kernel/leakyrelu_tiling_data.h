/*!
 * \file leakyrelu_tiling_data.h
 * \brief LeakyReLU tiling 下发数据（wisdom_qq 独立实现）
 *
 * u64 + 2×u32 + f32 = 20 字节（8 字节对齐后占 24 字节）；
 * 除切分参数外，负半轴斜率以 float 随 tiling 一次下发。
 */

#ifndef _LEAKYRELU_TILING_DATA_H_
#define _LEAKYRELU_TILING_DATA_H_

struct LeakyreluTilingData {
    uint64_t numElems;  /* 元素总数 */
    uint32_t coreSpan;  /* 单核连续窗口长度（64B 粒度对齐） */
    uint32_t tileSpan;  /* 单次 UB 往返元素上限（按 UB 容量折算） */
    float slope;        /* 属性 negative_slope：负半轴斜率 */
};
#endif
