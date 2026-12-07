/*!
 * \file softmax_tiling_data.h
 * \brief tiling data struct
 */

#ifndef _SOFTMAX_TILING_DATA_H_
#define _SOFTMAX_TILING_DATA_H_

struct SoftmaxTilingData {
    int64_t totalNum = 0;      // 总元素数量
    int64_t blockFactor = 1;   // 每个核处理的任务数（上界，实际按 units 均分）
    int64_t ubFactor = 0;      // 单次 UB 循环可处理的元素数（即末轴 chunk）
    int64_t outer = 0;         // dim 之前所有维度之积
    int64_t dimSize = 0;       // 归约轴长度 K
    int64_t inner = 0;         // dim 之后所有维度之积
    int64_t innerTile = 0;     // 非末轴场景下内层切块宽度
    int64_t lastDimChunk = 0;  // 末轴场景下单次可载入 UB 的元素数
    int64_t usedBlocks = 1;    // 实际使用的 AI Core 数
};
#endif
