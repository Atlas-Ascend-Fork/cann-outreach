#ifndef ATANH_TILING_H
#define ATANH_TILING_H

#include <cstdint>

/**
 * @brief Host侧与Kernel侧共用的Tiling数据结构。
 *
 * 使用标准C++语法定义（Host侧通过 gert::TilingContext::GetTilingData 赋值，
 * Kernel侧通过 REGISTER_TILING_DEFAULT + GET_TILING_DATA 解析）。
 */
struct AtanhTilingData {
    uint64_t totalLength; // 输入张量元素总数 N4*N3*N2*N1
    uint32_t tileNum;     // 每个核内数据分块个数
};

#endif // ATANH_TILING_H
