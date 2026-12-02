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

#include "add_custom_tiling.h"

#include "tiling/base/tensor_shape_util.h"
#include "tiling/tiling_api.h"

namespace optiling {

// Tiling 计算主逻辑
tpert::TilingError AddCustomTilingFunc(const tpert::TilingContext &context, tpert::TilingData *tilingData)
{
    if (tilingData == nullptr) {
        return tpert::TILING_DATA_INVALID;
    }
    auto *addTiling = static_cast<AddCustomTilingData *>(tilingData);

    auto x = context.GetInputTensor(0);
    auto y = context.GetInputTensor(1);
    auto z = context.GetOutputTensor(0);
    if (x == nullptr || y == nullptr || z == nullptr) {
        return tpert::TILING_DATA_INVALID;
    }

    // 获取输入/输出张量 shape
    auto xShape = x->GetShape();
    auto yShape = y->GetShape();
    auto zShape = z->GetShape();
    if (xShape == nullptr || yShape == nullptr || zShape == nullptr) {
        return tpert::TILING_DATA_INVALID;
    }

    // 校验: 仅支持 2 维张量, 且 x、y、z 形状完全一致
    if (xShape->GetDimCount() != 2 || yShape->GetDimCount() != 2 || zShape->GetDimCount() != 2) {
        return tpert::TILING_DATA_INVALID;
    }
    for (uint32_t i = 0; i < 2; ++i) {
        if (xShape->GetDim(i) != yShape->GetDim(i) || xShape->GetDim(i) != zShape->GetDim(i)) {
            return tpert::TILING_DATA_INVALID;
        }
    }

    // 计算总元素个数
    uint32_t totalLen = static_cast<uint32_t>(xShape->GetDim(0)) * static_cast<uint32_t>(xShape->GetDim(1));
    if (totalLen == 0) {
        return tpert::TILING_DATA_INVALID;
    }
    addTiling->totalVectorLen = totalLen;

    // 按 blockDim 切分 block
    addTiling->blockDim = TILING_DEFAULT_BLOCK_DIM;
    addTiling->totalBlockNum = (totalLen + addTiling->blockDim - 1) / addTiling->blockDim;

    // 获取 AI Core 数量, 将 block 均分给各 AI Core（向上取整）
    uint32_t coreNum = context.GetAICoreNum();
    if (coreNum == 0) {
        coreNum = 1;
    }
    addTiling->calBlockNum = (addTiling->totalBlockNum + coreNum - 1) / coreNum;

    return tpert::TILING_SUCCESS;
}

}  // namespace optiling

namespace ge {

// 对外暴露的 Tiling 入口, 命名规则: 算子注册名 + "Tiling"
tpert::TilingError AddCustomTiling(tpert::TilingContext context, tpert::TilingData *tilingData)
{
    return optiling::AddCustomTilingFunc(context, tilingData);
}

}  // namespace ge
