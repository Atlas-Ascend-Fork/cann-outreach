/*!
 * \file leakyrelu_tiling_data.h
 * \brief LeakyReLU tiling 数据（host 与 kernel 共享）
 *
 * 独立实现：属性 negative_slope 由 op_host Tiling 从 Attr 读出后，
 * 写入本结构随 tiling 一并下发到 AI Core，kernel 侧不再依赖任何 GM 属性张量。
 */
#ifndef _LEAKYRELU_TILING_DATA_H_
#define _LEAKYRELU_TILING_DATA_H_

struct LeakyreluTilingData {
    uint32_t totalLength;   // 张量总元素数
    uint32_t tileNum;       // 单核内分块数（Double Buffer 前）
    float    negativeSlope; // 属性：负半轴斜率 alpha
};
#endif
