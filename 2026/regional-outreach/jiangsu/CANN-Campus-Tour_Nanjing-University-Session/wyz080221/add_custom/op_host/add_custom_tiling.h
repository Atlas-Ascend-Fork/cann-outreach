/*
 * @file add_custom_tiling.h
 * host 与 kernel 共用的 tiling 数据结构定义
 *
 * tiling 数据只传一个标量:
 *   - totalLength: 展平后的总元素数 (N2 * N1)
 * 多核切分(余数由尾核兜底)与单核内分块、尾块处理均在 kernel 侧完成,
 * 因此任意 2 维 shape (含不可整除) 都能被完整、正确地处理。
 */
#ifndef ADD_CUSTOM_TILING_H
#define ADD_CUSTOM_TILING_H

#include "register/tilingdata_base.h"

namespace optiling {
BEGIN_TILING_DATA_DEF(TilingData)
    TILING_DATA_FIELD_DEF(uint32_t, totalLength); // 展平后的总元素数 N2 * N1
END_TILING_DATA_DEF;
REGISTER_TILING_DATA_CLASS(AddCustom, TilingData)
} // namespace optiling

#endif // ADD_CUSTOM_TILING_H
