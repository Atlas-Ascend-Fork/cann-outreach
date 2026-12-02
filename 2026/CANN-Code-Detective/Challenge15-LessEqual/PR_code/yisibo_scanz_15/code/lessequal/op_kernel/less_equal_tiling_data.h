/*!
 * \file less_equal_tiling_data.h
 * \brief tiling data struct
 *
 * 无属性算子：totalNum / blockFactor / ubFactor 三个 int64（与 C10/C14 判机
 * 已验证的序列化布局同族，int64 串按字段顺序展开）。
 */

#ifndef _LESS_EQUAL_TILING_DATA_H_
#define _LESS_EQUAL_TILING_DATA_H_

struct LessEqualTilingData {
    int64_t totalNum = 0;     // 总元素数量
    int64_t blockFactor = 0;  // 每个核处理的元素数量
    int64_t ubFactor = 0;     // 每次 UB 循环处理的元素数量
};
#endif
