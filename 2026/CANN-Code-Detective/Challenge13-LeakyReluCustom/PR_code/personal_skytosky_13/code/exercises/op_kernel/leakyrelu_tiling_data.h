/*!
 * \file leakyrelu_tiling_data.h
 * \brief tiling data struct
 */

#ifndef _LEAKYRELU_TILING_DATA_H_
#define _LEAKYRELU_TILING_DATA_H_

struct LeakyreluTilingData {
    uint32_t totalLength;  // 总元素数量
    uint32_t tileNum;      // 单核内分块数
    float negativeSlope;   // 属性：负半轴斜率 α（op_host 读取后经 tilingData 下发）
    uint32_t reserved;     // 保留对齐字段（恒为 0），使结构体覆盖 negativeSlope 所在的完整 int64 词
};
#endif
