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
// Tiling 常量和结构体 - kernel 和 host 共用
// 此文件只含纯 C/C++ 语法，不含 __aicore__、__gm__ 等 ASC 关键字
// ============================================================================

#pragma once

#include <cstdint>

// [CONFIG] 单次搬运/处理的数据量（元素数），影响 UB 内存占用
// half 输入输出 (2 bytes/el)，TILE_LENGTH=4096 → 单队列 8KB
// 三个双缓冲队列共 3 × 2 × 8KB = 48KB，UB 256KB 内安全
constexpr uint32_t TILE_LENGTH = 4096;
constexpr uint32_t DOUBLE_BUFFER = 2;

// add_custom Tiling 数据结构
// 约定：前 (blockNum - 1) 个核各处理 numPerCore 个元素（整 tile），
//       最后一个核处理 tailNumLastCore 个元素（含尾部不足一个 tile 的部分）
struct AddCustomTilingData {
    uint32_t blockNum;
    uint64_t totalLength;
    uint64_t numPerCore;
    uint64_t tailNumLastCore;
};
