/*!
 * \file softmax_tiling_data.h
 * \brief softmax tiling data struct
 *
 * 张量按 dim 视为 [outer, axisLen, inner] 三维：
 *   outer    = dim 之前所有维度乘积
 *   axisLen  = dim 维度大小（归一化长度）
 *   inner    = dim 之后所有维度乘积
 *
 * inner == 1（末轴 softmax）：按行处理，tileRows 为单次搬入的行数；
 * inner  > 1（非末轴）：按 [axisLen, inner] 的列 tile 处理，tileInner 为
 *   单次处理的列宽，tileAxis 为沿 axis 方向单次搬入的行数。
 */

/*
 * 与非规约算子的对比（对照 tanh_tiling_data.h）：
 *   tanh 的 tiling 只有 {totalLength, tileNum} 两个字段——“总共多少元素、
 *   切成几块”，因为逐元素算子只关心一维连续数据。
 *   softmax 的 tiling 必须额外携带五个结构性信息：
 *     axisLen / innerSize  —— 沿哪个轴归约、归约轴在内存里怎么分布
 *     tileRows / rowsPerCore —— 末轴路径按“行”分核
 *     tileAxis / tileInner / padInner / tilesInInner / totalTiles / tilesPerCore
 *                          —— 非末轴路径的二维 tile 网格与跨步搬运参数
 *   这些字段正是“规约算子必须感知张量维度结构”的直接体现。
 */
#ifndef _SOFTMAX_TILING_DATA_H_
#define _SOFTMAX_TILING_DATA_H_

struct SoftmaxTilingData {
    int64_t numRows = 0;      // outer（末轴路径的总行数）
    int64_t axisLen = 0;      // 归一化长度
    int64_t innerSize = 1;    // dim 之后的维度乘积；== 1 时走末轴路径
    int64_t tileRows = 1;     // 末轴路径：单次搬入行数
    int64_t rowsPerCore = 1;  // 末轴路径：每核处理行数（按行分核）
    int64_t tileAxis = 1;     // 非末轴路径：沿 axis 单次搬入行数（受 UB 限制）
    int64_t tileInner = 1;    // 非末轴路径：单次处理的列宽（≤ MAX_TILE_INNER）
    int64_t padInner = 1;     // 非末轴路径：列宽 32B 对齐后的值（跨步搬运的对齐行距）
    int64_t tilesInInner = 1; // 非末轴路径：inner 方向的 tile 数
    int64_t totalTiles = 1;   // 非末轴路径：tile 总数 = outer × tilesInInner
    int64_t tilesPerCore = 1; // 非末轴路径：每核处理 tile 数（按 tile 分核）
};
#endif