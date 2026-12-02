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
// add_custom 算子 tiling 数据计算（host 侧）

#include "add_custom_tiling.h"

#include <cstdint>

#include "op_def.h"
#include "op_def_utils.h"
#include "tiling/base/tiling_base.h"
#include "tiling/platform/platform_ascendc.h"
#include "tiling/utils/tiling_base.h"
#include "tiling/utils/utils.h"

namespace {

constexpr uint32_t kRank = add_custom_tiling::RANK;

// 计算 2 维 shape 的总元素数
uint32_t CalcTotalLen(const uint32_t *shape) {
  uint32_t total = 1;
  for (uint32_t i = 0; i < kRank; ++i) {
    total *= shape[i];
  }
  return total;
}

}  // namespace

// tiling key 生成入口（本算子只有一种 tiling 配置，返回 TILING_OK 即可）
TilingError TilingKey(const TilingData *tiling, TilingKeyData &tilingKeyData) {
  (void)tiling;
  (void)tilingKeyData;
  return TILING_OK;
}

// tiling 数据计算入口（由框架在算子运行前调用）
TilingError TilingDataEntry(const CNode *cnode, const char *tilingKey, AscendC::TilingData *tilingData) {
  (void)tilingKey;
  if (cnode == nullptr || tilingData == nullptr) {
    return TILING_NULLPTR;
  }

  auto *data = tilingData->Get<add_custom_tiling::AddCustomTilingData>();
  if (data == nullptr) {
    return TILING_NULLPTR;
  }

  // 输入顺序：0 = x，1 = y
  const auto *xTiling = cnode->input().Get<AscendC::TensorTilingData>(0);
  const auto *yTiling = cnode->input().Get<AscendC::TensorTilingData>(1);
  if (xTiling == nullptr || yTiling == nullptr) {
    return TILING_NULLPTR;
  }

  // 本算子要求输入均为 2 维，且 x、y shape 完全一致
  if (xTiling->rank_ != kRank || yTiling->rank_ != kRank) {
    return TILING_INNER_CALC_FAILED;
  }
  for (uint32_t i = 0; i < kRank; ++i) {
    if (xTiling->shape_[i] != yTiling->shape_[i]) {
      return TILING_INNER_CALC_FAILED;
    }
  }

  // 计算输出总元素数
  data->length = CalcTotalLen(xTiling->shape_);
  if (data->length == 0) {
    return TILING_INNER_CALC_FAILED;
  }

  // 线程块划分：前 (blockCount - 1) 个块各处理 blockDim 个元素，
  // 最后一块处理 tailBlockLen 个元素（无尾块时 tailBlockLen = 0）
  data->blockDim = (data->length < add_custom_tiling::MAX_BLOCK_DIM) ? data->length
                                                                     : add_custom_tiling::MAX_BLOCK_DIM;
  data->blockCount = (data->length + data->blockDim - 1) / data->blockDim;
  data->tailBlockLen = data->length % data->blockDim;

  return TILING_OK;
}
