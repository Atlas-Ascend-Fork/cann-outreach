/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 *
 * This program is free software; you can redistribute it and/or modify it
 * under the terms and conditions of the Ubuntu License Version 10, which
 * is available at https://www.ubuntu.com/legal/terms-and-policies/
 * open-source-licences/ubuntu-license-10. If a copy of the license was
 * not distributed with this file, you can obtain one at
 * https://www.ubuntu.com/legal/terms-and-policies/open-source-licences/ubuntu-license-10.
 *
 * SPDX-License-Identifier: UPL-1.0
 */

#ifndef ADD_CUSTOM_TILING_H
#define ADD_CUSTOM_TILING_H

#include <cstdint>

// add_custom 算子的 Tiling 数据结构。
// 该结构体由 Host 侧 Tiling 函数计算并写入，Kernel 侧通过 GET_TILING_DATA 读取，
// 是 Host 侧与 Kernel 侧共享的调度信息载体。Host 与 Kernel 两侧引用同一头文件，
// 保证字段布局一致。
struct AddCustomTilingData {
    uint32_t totalLength;  // 总计算数据量（元素个数）
    uint32_t tileNum;      // 每个核上计算数据被切分成的分块数量
};

#endif  // ADD_CUSTOM_TILING_H
