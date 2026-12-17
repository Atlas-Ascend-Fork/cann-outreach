/*!
 * \file silu_tiling_data.h
 * \brief tiling data struct
 *
 * 字段名与顺序不可调整：
 *   tests/ut/op_kernel/test_silu.cpp 里写死了 totalLength / tileNum；
 *   tests/ut/op_host/test_silu_tiling.cpp 按 int64 逐字比对
 *   word0 = totalLength | (tileNum << 32) = 16384 | (8 << 32) = 34359754752，
 *   因此 totalLength 必须是第 1 个字段、tileNum 必须是第 2 个字段，且都为 uint32。
 */

#ifndef _SILU_TILING_DATA_H_
#define _SILU_TILING_DATA_H_

struct SiluTilingData {
    uint32_t totalLength; // 总元素数量
    uint32_t tileNum;     // 单核内分块数
};
#endif
