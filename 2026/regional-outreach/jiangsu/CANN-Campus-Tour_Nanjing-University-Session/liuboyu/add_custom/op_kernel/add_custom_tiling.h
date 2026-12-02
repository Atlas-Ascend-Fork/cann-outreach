/**
 * @file add_custom_tiling.h
 * @brief add_custom 算子 Tiling 数据结构定义（Host 侧与核函数侧共用）。
 *
 * Host 侧 TilingFunc 计算并写入该结构体，核函数侧通过
 * REGISTER_TILING_DEFAULT + GET_TILING_DATA 反序列化读取。
 *
 * 字段说明：
 *   totalLength : 输入张量 x 的总元素个数（2 维 shape [N2, N1] => N2 * N1）
 *   tileNum     : 单核数据切分的块数（核内流水分块数量）
 */
#ifndef ADD_CUSTOM_TILING_H
#define ADD_CUSTOM_TILING_H

#include <cstdint>

struct AddCustomTilingData {
    uint32_t totalLength;  // 总计算数据量（元素个数）
    uint32_t tileNum;      // 每个核上总计算数据分块个数
};

#endif  // ADD_CUSTOM_TILING_H
