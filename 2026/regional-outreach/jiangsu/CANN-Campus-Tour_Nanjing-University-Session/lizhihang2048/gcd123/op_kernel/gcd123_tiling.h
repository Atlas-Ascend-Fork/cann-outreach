/**
 * Gcd123 算子 TilingData 结构定义
 *
 * 该结构体由 Host 侧 TilingFunc 填充，序列化后传给 Kernel 侧，
 * Kernel 侧通过 REGISTER_TILING_DEFAULT + GET_TILING_DATA 解析。
 * Host 侧与 Kernel 侧必须使用完全一致的字段定义（POD 结构体）。
 */
#ifndef GCD123_TILING_H
#define GCD123_TILING_H

#include <cstdint>

struct Gcd123TilingData {
    uint32_t totalLength;      // 输出（广播后 shape）总元素个数
    uint32_t blockBaseLen;     // 每个核处理的基础元素个数 = totalLength / 核数
    uint32_t blockRemainder;   // 前 blockRemainder 个核各额外处理 1 个元素（处理余数）
    uint32_t tileLength;       // 每个 tile 的元素个数（一个 tile 的 GM->UB 搬运量）
};

#endif  // GCD123_TILING_H
