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
// InplaceRsqrt — Tiling 常量 + Tiling 结构体（Host 与 Kernel 共用）
// ============================================================================
// 本文件只含纯 C/C++ 语法，不含 __aicore__、__gm__ 等 ASC 关键字，
// 因此可以同时被 op_host/*.asc（Host 侧）和 op_kernel/*.asc（Device 侧）包含。
// ============================================================================

#pragma once

#include <cstdint>

// ---------------------------------------------------------------------------
// [CONFIG] 单次搬运 / 计算的元素数（half 元素）
//   TILE_LENGTH = 8192 → 每块 8192 × 2B = 16 KB
//   UB 占用 = 2(输入队列 + 输出队列) × DOUBLE_BUFFER × 16 KB = 64 KB
//   Atlas A2 单核 UB 为 192 KB，余量充足；
//   16 KB 的连续 DMA 已远高于 MTE 的效率拐点（约 512 B），
//   同时分块数足够多，保证 MTE2 / Vector / MTE3 三级流水能充分重叠。
//   调优建议：带宽受限算子可在 4096 ~ 16384 之间试探，
//   过大反而会减少分块数、削弱流水重叠。
// ---------------------------------------------------------------------------
constexpr uint32_t TILE_LENGTH = 8192;

// 队列深度 = 2 → 双缓冲（Double Buffer），搬运与计算互相掩盖
constexpr uint32_t DOUBLE_BUFFER = 2;

// ---------------------------------------------------------------------------
// [CONFIG] 核间切分粒度（half 元素）
//   256 × 2B = 512 B，使每个核的起始地址天然 512 B 对齐，
//   既满足 DataCopy 的 32 B 对齐约束，又对齐到 HBM 访问粒度，
//   避免跨核地址错位带来的读写放大。
// ---------------------------------------------------------------------------
constexpr uint32_t ALIGN_ELEMENT = 256;

// ---------------------------------------------------------------------------
// Tiling 数据结构 — Host 侧算好后整体拷到 Device，核函数按 blockIdx 取用
//   结构体大小 32 B（4 + 4 + 8 + 8 + 8），便于 32 B 对齐搬运
// ---------------------------------------------------------------------------
struct InplaceRsqrtTilingData {
    uint32_t blockNum;          // 实际启动（使用）的核数
    uint32_t reserved;          // 对齐填充，保持 8 B 对齐
    uint64_t totalLength;       // 张量总元素数（4 维 ND 展平后）
    uint64_t numPerBlock;       // 前 blockNum-1 个核各自处理的元素数（ALIGN_ELEMENT 对齐）
    uint64_t tailNumLastBlock;  // 最后一个核处理的元素数（尾块，可能不对齐）
};
