/*!
 * \file softmax_tiling_data.h
 * \brief tiling data struct
 */

#ifndef _SOFTMAX_TILING_DATA_H_
#define _SOFTMAX_TILING_DATA_H_

// 说明：
//   softmax(x)[dim] = exp(x - max(x)) / sum(exp(x - max(x)))
//   将输入视为 [O, A, I] 三维（A 为 softmax 轴），并区分为两条计算路径：
//     mode == 0 (LAST)    : I == 1，按行做规约，行内元素补齐到 32B；
//     mode == 1 (NONLAST) : I > 1，按 (o, iTile) 任务沿 A 轴三趟流式处理。
//   前三个字段为模板原有字段，保留以兼容 UT 源码；新字段全部追加在尾部。
struct SoftmaxTilingData {
    int64_t totalNum = 0;     // 总元素数量
    int64_t blockFactor = 1;  // 每个核处理的元素数量（保留字段）
    int64_t ubFactor = 0;     // 每次 UB 循环处理的元素数量（保留字段）
    int64_t outer = 0;        // O：softmax 轴之前所有维度的乘积
    int64_t axis = 0;         // A：softmax 轴长度
    int64_t inner = 0;        // I：softmax 轴之后所有维度的乘积
    int64_t mode = 0;         // 0: LAST(I == 1)；1: NONLAST(I > 1)
    int64_t strideRow = 0;    // LAST：行在 UB 中补齐后的 stride（元素数，8 的整数倍）
    int64_t rowChunk = 0;     // LAST：每个 UB 批次处理的行数
    int64_t taskCount = 0;    // NONLAST：任务总数 = O * ceil(I / iTile)
    int64_t iTile = 0;        // NONLAST：每个任务处理的内层列数（8 对齐）
    int64_t aChunk = 0;       // NONLAST：每批沿 A 轴搬运的行数
    int64_t reserved = 0;     // 预留
};
#endif
