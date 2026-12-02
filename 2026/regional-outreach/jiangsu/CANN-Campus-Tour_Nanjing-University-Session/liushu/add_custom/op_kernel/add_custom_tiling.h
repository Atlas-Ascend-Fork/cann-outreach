/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#pragma once

#include <cstdint>

// UB 单次搬运/计算的元素个数（FP16 下 8192 元素 = 16KB，远小于 UB 容量）
constexpr uint32_t TILE_LENGTH = 8192;
// Double Buffer 份数：输入输出各 2 份，搬运与计算流水并行
constexpr uint32_t DOUBLE_BUFFER = 2;

/**
 * Host 侧计算、Kernel 侧读取的 Tiling 结构。
 * 字段顺序与大小两端必须完全一致，否则 tiling 数据会错位。
 */
struct AddTilingData {
    uint32_t blockNum;        // 实际启用的 AI Core 核数
    uint64_t totalLength;     // 元素总数
    uint64_t numPerCore;      // 前 blockNum-1 个核各自处理的元素数
    uint64_t tailNumLastCore; // 最后一个核处理的元素数（尾核）
};
