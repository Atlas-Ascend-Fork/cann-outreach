/*!
 * \file softmax_tiling_data.h
 * \brief tiling data struct
 */

#ifndef _SOFTMAX_TILING_DATA_H_
#define _SOFTMAX_TILING_DATA_H_

struct SoftmaxTilingData {
    // 兼容模板 UT 中使用的旧字段，新 kernel 使用下面的结构化字段
    int64_t totalNum = 0;     // 总元素数量
    int64_t blockFactor = 1;  // 每个核处理的元素/行数
    int64_t ubFactor = 0;     // UB 单次处理规模

    // 把输入按 dim 展平成 outer * reduce * inner
    int64_t outer = 0;        // dim 之前所有维度的乘积
    int64_t reduce = 0;       // dim 维长度
    int64_t inner = 0;        // dim 之后所有维度的乘积

    // 并行划分
    int64_t rowsPerCore = 0;    // last-axis 路径：每核处理的行数
    int64_t itemsPerCore = 0;   // 非 last-axis 路径：每核处理的 item 数
    int64_t innerBlock = 0;     // 非 last-axis 路径：单次处理的列块（16 元素对齐）
    int64_t blocksPerOuter = 0; // 每个 outer 行被切成多少个列块

    // UB 规模
    int64_t tileElems = 0;      // last-axis 单次处理的元素数
    int64_t lastAxis = 0;       // 1: reduce 维在最后，0: 非最后
    int64_t fullLoad = 0;       // 1: 一次搬入整个 reduce 长度

    // last-axis 且 reduce 很小（当前为 2）时启用成组向量化路径：
    // smallR = 1，此时 tileElems 表示每组处理的行数（不是元素数）。
    int64_t smallR = 0;

    // 非 last-axis：一次 DataCopyPad 成组搬入/搬出的行数（>1 时按 innerBlock 为行间距）
    int64_t rowTile = 1;

    // last-axis 且 reduce 较小（<=128）时：一次成组处理的行数与行间距（16 元素对齐）。
    // chunkRows = 0 表示不使用该路径。
    int64_t chunkRows = 0;
    int64_t chunkPitch = 0;
};
#endif
