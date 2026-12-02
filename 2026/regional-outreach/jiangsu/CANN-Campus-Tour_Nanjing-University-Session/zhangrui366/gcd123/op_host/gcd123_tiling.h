/**
 * @file gcd123_tiling.h
 * @brief Gcd123 算子的 Tiling 数据结构定义（Host 侧与 Kernel 侧共享）。
 *
 * 本文件同时被 op_host/gcd123.cpp 与 op_kernel/gcd123.cpp 包含，是两侧唯一的
 * 数据契约：Host 侧 TilingFunc 逐字段填充，框架序列化后随任务下发；Kernel 侧
 * 通过 GET_TILING_DATA 反序列化读取。
 *
 * 坐标约定
 * --------
 * 输出 out 的 4 维形状记作 [N4, N3, N2, N1]，并视作 [outer, N1] 的二维矩阵：
 *   outN1    = N1                 一行的元素数
 *   outOuter = N4 * N3 * N2       行数
 * 于是切块只需在一维上推进（先行号，再行内偏移），broadcast 索引的维护因此变得简单。
 *
 * 有效 stride
 * -----------
 * selfS*/otherS* 为"有效 stride"：某维若被广播（该输入在该维长度为 1），有效
 * stride 置 0；否则为其自身行主序 stride。这样
 *   inputOffset = i4*s4 + i3*s3 + i2*s2 + i1*s1
 * 对广播维自然折叠为 0，Kernel 内无需逐维判断广播。
 *
 * 所有字段均为 4 字节 POD 且无填充，保证 Host / Kernel 两侧内存布局一致。
 */
#ifndef GCD123_TILING_H
#define GCD123_TILING_H

#include <cstdint>

#include "register/tilingdata_base.h"

namespace optiling {

BEGIN_TILING_DATA_DEF(Gcd123TilingData)
    // ---- 多核切分 ----
    TILING_DATA_FIELD_DEF(uint32_t, coreNum);      // 实际参与计算的 AI Core 数（= blockDim）
    TILING_DATA_FIELD_DEF(uint32_t, rowsPerCore);  // 每核负责的行数（32 元素对齐；末核可能不足）

    // ---- 输出形状 ----
    TILING_DATA_FIELD_DEF(uint32_t, outN4);        // N4
    TILING_DATA_FIELD_DEF(uint32_t, outN3);        // N3
    TILING_DATA_FIELD_DEF(uint32_t, outN2);        // N2
    TILING_DATA_FIELD_DEF(uint32_t, outN1);        // N1（行内元素数）
    TILING_DATA_FIELD_DEF(uint32_t, outOuter);     // N4 * N3 * N2（行数）

    // ---- 输入有效 stride（广播维为 0）----
    TILING_DATA_FIELD_DEF(uint32_t, selfS4);
    TILING_DATA_FIELD_DEF(uint32_t, selfS3);
    TILING_DATA_FIELD_DEF(uint32_t, selfS2);
    TILING_DATA_FIELD_DEF(uint32_t, selfS1);
    TILING_DATA_FIELD_DEF(uint32_t, otherS4);
    TILING_DATA_FIELD_DEF(uint32_t, otherS3);
    TILING_DATA_FIELD_DEF(uint32_t, otherS2);
    TILING_DATA_FIELD_DEF(uint32_t, otherS1);

    // ---- 输入最内维长度（1 = 该维被广播；outN1 = 不广播）----
    TILING_DATA_FIELD_DEF(uint32_t, selfN1);
    TILING_DATA_FIELD_DEF(uint32_t, otherN1);

    // ---- UB 切块 ----
    TILING_DATA_FIELD_DEF(uint32_t, tileRows);     // 单 tile 行数
    TILING_DATA_FIELD_DEF(uint32_t, tileElems);    // 单 tile 元素数（= tileRows * outN1）

    // ---- 算法参数 ----
    TILING_DATA_FIELD_DEF(uint32_t, maxIter);      // 向量 GCD 通用路径的最大迭代次数
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(Gcd123, Gcd123TilingData)

} // namespace optiling

#endif // GCD123_TILING_H
