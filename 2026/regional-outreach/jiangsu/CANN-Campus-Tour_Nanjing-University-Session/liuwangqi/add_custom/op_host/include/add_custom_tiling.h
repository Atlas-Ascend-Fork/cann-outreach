// Copyright (c) 2026 Huawei Technologies Co., Ltd.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
//
// add_custom 算子 tiling 数据结构定义（host 侧与 kernel 侧共用）

#ifndef OP_HOST_INCLUDE_ADD_CUSTOM_TILING_H
#define OP_HOST_INCLUDE_ADD_CUSTOM_TILING_H

#include <cstdint>

#include "tiling/base/tiling_base.h"

namespace add_custom_tiling {

constexpr uint32_t RANK = 2;
constexpr uint32_t MAX_BLOCK_DIM = 256;  // 每个线程块最多处理的元素数

struct AddCustomTilingData : public AscendC::TilingData {
  uint32_t blockDim{0};     // 每个线程块处理的元素数
  uint32_t blockCount{0};   // 线程块总数
  uint32_t tailBlockLen{0}; // 尾块元素数（0 表示无尾块）
  uint32_t length{0};       // 输出张量总元素数
};

}  // namespace add_custom_tiling

#endif  // OP_HOST_INCLUDE_ADD_CUSTOM_TILING_H
