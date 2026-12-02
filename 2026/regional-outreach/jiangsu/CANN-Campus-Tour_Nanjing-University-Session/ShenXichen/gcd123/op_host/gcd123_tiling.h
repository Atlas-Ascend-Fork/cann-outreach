/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * All rights reserved.
 * This file is a part of the CANN Open Source Software.
 *
 * 文件功能:
 *   gcd123 算子 Tiling 数据结构定义。
 *   Host 侧在 do_tiling 阶段填充, Kernel 侧通过 GetTilingParam 读取。
 *
 * 约定:
 *   - 所有 Shape 均为 4 维, 按 [dim0, dim1, dim2, dim3] = [N4, N3, N2, N1] 存储。
 *   - selfStride/otherStride 为输入张量在"输出索引空间"上的有效步长:
 *       某维广播(该维尺寸为 1)时步长为 0, 否则为该输入自身连续内存布局中的步长。
 *   - Kernel 侧对输出 4 维索引 (i0, i1, i2, i3) 计算:
 *         selfIdx  = i0*selfStride[0]  + i1*selfStride[1]  + i2*selfStride[2]  + i3*selfStride[3]
 *         otherIdx = i0*otherStride[0] + i1*otherStride[1] + i2*otherStride[2] + i3*otherStride[3]
 *   即可正确完成任意 Broadcast 组合下的逐元素读取。
 */

#ifndef GCD123_TILING_H
#define GCD123_TILING_H

#include <cstdint>

#include "tiling/tiling_base.h"
#include "tiling/platform_ascendc.h"

namespace gcd123 {

constexpr int32_t kDims = 4;

// gcd123 算子 Tiling 数据
struct Gcd123TilingData : public te::TilingData {
    te::Dim4 outShape{};   // 输出 Shape(两输入 Broadcast 后的结果)
    te::Dim4 selfShape{};  // self 输入 Shape(4 维)
    te::Dim4 otherShape{}; // other 输入 Shape(4 维)
    uint32_t selfTotal{0};   // self 元素总数
    uint32_t otherTotal{0};  // other 元素总数
    uint32_t outTotal{0};    // 输出元素总数
    uint32_t selfStride[kDims]{};   // self 在输出索引空间上的有效步长
    uint32_t otherStride[kDims]{};  // other 在输出索引空间上的有效步长
};

// 便于 Host/Kernel 两侧使用
typedef Gcd123TilingData Gcd123Tiling;

}  // namespace gcd123

#endif  // GCD123_TILING_H
