/*!
 * \file addcmul_tiling_data.h
 * \brief Addcmul tiling 下发数据（wisdom_qq 独立实现）
 *
 * u64 + 2×u32 + f32 = 20 字节（8 字节对齐占 24 字节）；
 * 三输入一输出的乘加缩放系数 value 以 float 随 tiling 下发。
 */

#ifndef _ADDCMUL_TILING_DATA_H_
#define _ADDCMUL_TILING_DATA_H_

struct AddcmulTilingData {
    uint64_t numElems;  /* 元素总数（三输入同形同量，host 侧已校验一致性） */
    uint32_t coreSpan;  /* 单核连续窗口长度（64B 粒度对齐） */
    uint32_t tileSpan;  /* 单次 UB 往返元素上限（按 UB 容量折算） */
    float scale;        /* 属性 value：乘积缩放系数 */
};
#endif
