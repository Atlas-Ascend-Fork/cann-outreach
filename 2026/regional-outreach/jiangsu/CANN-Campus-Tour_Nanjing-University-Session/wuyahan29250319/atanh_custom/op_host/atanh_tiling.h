/**
 * @file atanh_tiling.h
 * @brief AtanhCustom 算子的 Tiling 数据结构定义。
 *
 * Host 侧 TilingFunc 把切分结果写入该结构，Kernel 侧通过 GET_TILING_DATA
 * 取回同一份数据，两侧的字段顺序、类型必须完全一致。
 */
#ifndef ATANH_CUSTOM_TILING_H
#define ATANH_CUSTOM_TILING_H

#include <cstdint>

#include "register/tilingdata_base.h"

namespace optiling {
BEGIN_TILING_DATA_DEF(TilingData)
// 参与计算的元素总个数（按输入 shape [N4, N3, N2, N1] 展平后的元素数）
TILING_DATA_FIELD_DEF(uint32_t, totalLength);
// 每个核把自己负责的数据再切成 tileNum * BUFFER_NUM 块搬运计算
TILING_DATA_FIELD_DEF(uint32_t, tileNum);
END_TILING_DATA_DEF;

// 与算子原型 AtanhCustom 绑定，框架按此对应关系把 tiling 数据下发到 Kernel
REGISTER_TILING_DATA_CLASS(AtanhCustom, TilingData)
} // namespace optiling

#endif // ATANH_CUSTOM_TILING_H
