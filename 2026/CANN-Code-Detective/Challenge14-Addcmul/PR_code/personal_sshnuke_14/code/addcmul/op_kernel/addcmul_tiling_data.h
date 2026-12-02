/*!
 * \file addcmul_tiling_data.h
 * \brief Addcmul 算子的 TilingData 结构
 */

#ifndef _ADDCMUL_TILING_DATA_H_
#define _ADDCMUL_TILING_DATA_H_

struct AddcmulTilingData {
    int64_t totalNum = 0;     // 三路输入/输出的总元素数（三输入同形状）
    int64_t blockFactor = 1;  // 每个核负责的元素数（尾核可能不足该值）
    int64_t ubFactor = 0;     // 每次 UB 循环处理的元素数
    float value = 1.0f;       // 属性 value：乘积缩放系数（缺省 1.0）
    int32_t reserved = 0;     // 显式补齐字段，保证 TilingData 序列化结果确定
};
#endif
