/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

// ============================================================================
// add_custom 算子 Tiling 数据结构（kernel 与 host 共用）
// ----------------------------------------------------------------------------
// 说明：本文件只允许出现纯 C/C++ 语法，不允许出现 __aicore__ / __gm__ 等 ASC
// 关键字，因为它会被 op_kernel/*.asc 与 op_host/*.asc 两侧同时 #include。
// ============================================================================

#pragma once

#include <cstdint>

// ----------------------------------------------------------------------------
// [CONFIG] 单次搬入 UB 并参与计算的数据量（元素个数）
//   float16 每个元素 2 Byte，TILE_LENGTH = 8192 时单个 Buffer = 16 KB；
//   x / y / z 共 3 个 Buffer，双缓冲 ×2 → 96 KB，可容纳于 910B 的 192 KB UB。
//   该值同时决定了 DataCopy 的最小搬运粒度，取 8192 可让每次 DMA 都是 16 KB 大包。
// ----------------------------------------------------------------------------
constexpr uint32_t TILE_LENGTH = 8192;

// [CONFIG] 每个队列开几块 Buffer（2 = 双缓冲，让 MTE2 搬运与 Vector 计算流水并行）
constexpr uint32_t DOUBLE_BUFFER = 2;

// [CONFIG] DMA 搬运的对齐粒度：UB <-> GM 要求 32 Byte 对齐
constexpr uint32_t ALIGN_BYTES = 32;

// ----------------------------------------------------------------------------
// [DATA] Host 计算、运行时下发给 Kernel 的 Tiling 参数
//   注意：结构体成员顺序 = 内存布局。kernel 侧用 reinterpret_cast 按同一顺序
//   读取，因此字段顺序 / 类型一旦发布就不要再调整。
// ----------------------------------------------------------------------------
struct AddTilingData {
    uint32_t blockNum;         // 实际启用的 AI Core（Vector Core）个数
    uint32_t shapeN2;          // 输入 shape 第 0 维：如 [N2, N1] 中的 N2
    uint32_t shapeN1;          // 输入 shape 第 1 维：如 [N2, N1] 中的 N1
    uint64_t totalLength;      // 总元素数 = shapeN2 * shapeN1（ND 格式按行展平后连续）
    uint64_t numPerCore;       // 每个核负责的元素数（最后一个核除外）
    uint64_t tailNumLastCore;  // 最后一个核负责的元素数（处理整块切分后的尾巴）
};
