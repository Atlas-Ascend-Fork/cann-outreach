/**
 * @file add_custom_tiling.h
 * @brief add_custom 算子 tiling 函数声明
 */

#ifndef ADD_CUSTOM_TILING_H
#define ADD_CUSTOM_TILING_H

#include <cstddef>
#include <cstdint>
#include <vector>

#include "tiling/base/tiling_base.h"

namespace tiling {

/**
 * @brief add_custom 算子 tiling 函数
 *
 * 计算并写入 tiling 数据 (总元素数 totalSize), 供算子内核读取。
 * 内核侧根据 GetBlockDim()/GetBlockIdx() 自行划分每个 AI Core 的处理范围。
 *
 * @param[in]  attrs        算子属性
 * @param[in]  inputs       输入张量描述 (x, y)
 * @param[in]  outputs      输出张量描述 (z)
 * @param[in]  primitiveDesc 算子原语描述
 * @param[out] tilingData   tiling 数据缓冲区
 * @param[out] tilingSize   tiling 数据大小 (字节)
 * @retval TILING_OK 成功
 */
TilingError AddCustomTilingFunc(const BaseAttrRefMap &attrs,
                                const std::vector<TensorDesc> &inputs,
                                const std::vector<TensorDesc> &outputs,
                                BasePrimitiveDesc &primitiveDesc,
                                uint8_t **tilingData,
                                size_t *tilingSize);

}  // namespace tiling

#endif  // ADD_CUSTOM_TILING_H
