/*!
 * \file softmax_tiling_data.h
 * \brief tiling data struct
 */

#ifndef _SOFTMAX_TILING_DATA_H_
#define _SOFTMAX_TILING_DATA_H_

struct SoftmaxTilingData {
    int64_t totalNum = 0;        // 总元素数量
    int64_t outer = 1;           // prod(shape[0..dim-1])，归约轴之前的元素组数
    int64_t axisLen = 1;         // shape[dim]，归约长度
    int64_t inner = 1;           // prod(shape[dim+1..])，归约轴之后的最内维长度（行内步长）
    int64_t innerBlock = 1;      // inner>1 时每次处理的列块大小
    int64_t blocksPerInner = 1;  // inner 被切分的列块数
    int64_t totalGroups = 1;     // 总任务组数 = outer * blocksPerInner
    int64_t groupsPerCore = 1;   // 每个核处理的任务组数
    int64_t tileLen = 1;         // inner==1 时沿归约轴的 UB 分片长度
    int64_t dtypeSel = 0;        // 输入类型：0=float16, 1=float32, 2=bfloat16
};
#endif
