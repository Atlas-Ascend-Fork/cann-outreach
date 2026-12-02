/*!
 * \file relu_tiling_data.h
 * \brief Relu算子tiling数据结构定义
 *
 * 该结构体host侧与kernel侧共用：host侧在TilingFunc中计算分块参数并保存，
 * kernel侧通过GET_TILING_DATA_WITH_STRUCT获取后驱动核内并行切分。
 * 采用标准C++结构体定义（新版自定义算子TilingData方式）。
 */

#ifndef _RELU_TILING_DATA_H_
#define _RELU_TILING_DATA_H_

#include <cstdint>

/*!
 * \brief Relu算子tiling数据
 *
 * - totalNum: 算子总元素个数（输入shape各维乘积，4维ND下为N4*N3*N2*N1）
 * - blockFactor: 每个AI Core基础段处理的元素个数（ceil(totalNum / coreNum)）
 * - ubFactor: 核内单次迭代搬移/计算的元素个数（按向量单元对齐）
 */
struct ReluTilingData {
    int64_t totalNum = 0;
    int64_t blockFactor = 0;
    int64_t ubFactor = 0;
};

#endif // _RELU_TILING_DATA_H_
