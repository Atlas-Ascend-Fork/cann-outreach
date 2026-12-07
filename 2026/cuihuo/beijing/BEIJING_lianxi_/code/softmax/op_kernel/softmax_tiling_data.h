/*!
 * \file softmax_tiling_data.h
 * \brief tiling data struct
 */

#ifndef _SOFTMAX_TILING_DATA_H_
#define _SOFTMAX_TILING_DATA_H_

struct SoftmaxTilingData {
    int64_t totalNum = 0;     // 总元素数量
    int64_t blockFactor = 1;  // 每个核处理的工作单元数量
    int64_t ubFactor = 0;     // 每次 UB 循环处理的元素数量
    int64_t outer = 1;        // 归约轴之前的维度乘积
    int64_t axis = 1;         // 归约轴长度
    int64_t inner = 1;        // 归约轴之后的维度乘积
    int64_t chunkA = 0;       // 内部非末轴模式：单次搬运行数
    int64_t chunkB = 0;       // 内部非末轴模式：单次搬运列数
    int64_t lastAxis = 1;     // 1: 归约轴为末轴；0: 内部非末轴
};
#endif
