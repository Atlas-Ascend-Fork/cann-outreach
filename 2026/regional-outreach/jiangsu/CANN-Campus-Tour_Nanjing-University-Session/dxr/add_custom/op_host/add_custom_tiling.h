/**
 * @file add_custom_tiling.h
 * @brief add_custom 算子 tiling 数据结构与 tiling 函数声明
 *
 * tiling 数据结构在 host 端 (tiling 函数) 与 kernel 端 (Ascend C) 之间共享,
 * 因此本头文件会被 host 与 kernel 双方编译。
 */

#ifndef ADD_CUSTOM_TILING_H
#define ADD_CUSTOM_TILING_H

#include <cstdint>

#include "tiling/tiling_base.h"

// tiling key (用于框架识别 tiling 数据结构, 取值需全局唯一)
constexpr uint32_t ADD_CUSTOM_TILING_KEY = 1;

namespace optiling {

// add_custom 算子 tiling 数据结构
struct TilingData : public tm_tensor::TilingBase {
  uint32_t blockNum;  // 参与计算的 AIV 核数量
  uint32_t blockDim;  // 每个 AIV 核计算的元素数量
  uint32_t totalLen;  // 输入张量的总元素数量
};

// tiling 函数声明 (host 端实现, 由框架在每次执行前调用)
void AddCustomTilingFunc(TilingData *tiling, uint32_t xLen, uint32_t yLen,
                         const tm_tensor::TilingBase *x, const tm_tensor::TilingBase *y,
                         tm_tensor::TilingBase *z);

// 注册 tiling 函数与 tiling 数据结构
TILING_DATA_DEF(AddCustomTiling, TilingData, ADD_CUSTOM_TILING_KEY);

}  // namespace optiling

#endif  // ADD_CUSTOM_TILING_H
