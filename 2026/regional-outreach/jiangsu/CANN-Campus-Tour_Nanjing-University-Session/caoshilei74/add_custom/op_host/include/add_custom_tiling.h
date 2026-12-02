/*
 * Copyright (c) 2024 Huawei Technologies Co., Ltd.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#ifndef ADD_CUSTOM_TILING_H
#define ADD_CUSTOM_TILING_H

#include <cstdint>

#include "tiling/platform.h"
#include "tiling/base/tiling_data_base.h"

// 每个 block 处理的元素个数
constexpr uint32_t TILING_DEFAULT_BLOCK_DIM = 8;

using namespace ge;

// add_custom 算子 Tiling 数据结构
typedef struct {
    TilingBase base;         // Tiling 基类
    uint32_t blockDim;       // 每个 block 处理的元素个数
    uint32_t calBlockNum;    // 每个 AI Core 需要处理的 block 数量
    uint32_t totalBlockNum;  // 输入数据总共切分的 block 数量
    uint32_t totalVectorLen; // 输入/输出张量的总元素个数
} AddCustomTilingData;

#endif  // ADD_CUSTOM_TILING_H
