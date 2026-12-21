/*!
 * \file softmax_tiling_data.h
 * \brief tiling data struct
 */

#ifndef _SOFTMAX_TILING_DATA_H_
#define _SOFTMAX_TILING_DATA_H_

struct SoftmaxTilingData {
    int64_t totalNum = 0;     // 总元素数量
    int64_t blockFactor = 1;  // 每个核处理的元素数量
    int64_t ubFactor = 0;     // 每次 UB 循环处理的元素数量
    // 沿 dim 归一化时把输入视为 [outer, reduce, inner]，inner == 1 表示 dim 为末轴
    int64_t outer = 1;
    int64_t reduce = 1;
    int64_t inner = 1;
    int64_t numUnits = 0;       // 任务单元数：末轴模式为行数，非末轴模式为 outer * 内轴分块数
    int64_t unitsPerCore = 1;   // 每核任务单元数
    int64_t reduceTile = 1;     // 末轴模式沿 reduce 的分块大小
    int64_t innerTile = 1;      // 非末轴模式沿 inner 的分块大小
    int64_t numInnerTiles = 1;  // 非末轴模式内轴分块数
    int64_t lastDim = 1;        // 1 表示 dim 为末轴（inner == 1）
};
#endif