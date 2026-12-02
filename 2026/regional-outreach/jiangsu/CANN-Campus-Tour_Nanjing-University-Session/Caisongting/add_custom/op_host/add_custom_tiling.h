/**
 * @file    add_custom_tiling.h
 * @brief   add_custom 算子 host 侧 Tiling API
 *
 * 由算子框架在 host 侧调用 TilingEntry，将输入张量形状 [N2, N1]
 * 计算出的元素总数 size 写入 AddCustomTilingData，再随算子下发给 kernel。
 *
 * 注意：CANN 不同版本的 host tiling 基类接口略有差异，以下按常用
 * optiling 模板风格编写；如本地 toolkit 版本接口不一致，仅需调整
 * 取形状的方式，size 的填充逻辑不变。
 */
#ifndef ADD_CUSTOM_TILING_H
#define ADD_CUSTOM_TILING_H

#include <cstdint>

#include "tiling_base.h"
#include "add_custom_tiling_data.h"

namespace optiling {

/**
 * @brief 计算 tiling：size = N2 * N1
 * @param node   当前算子节点
 * @param tiling 框架分配的 tiling 内存
 */
template <typename T>
static void AddCustomTiling(const CNode *node, T *tiling)
{
    AddCustomTilingData *customTiling = (AddCustomTilingData *)tiling;

    // 取输入 0（x）的形状，约定为 2 维 [N2, N1]
    uint32_t n2 = node->x().shape(0).dim(0);  // N2
    uint32_t n1 = node->x().shape(0).dim(1);  // N1

    customTiling->size = n2 * n1;
}

}  // namespace optiling

/**
 * @brief 框架调用的 tiling 入口
 */
template <typename T>
void TilingEntry(const CNode *node, T *tiling)
{
    optiling::AddCustomTiling<T>(node, tiling);
}

#endif  // ADD_CUSTOM_TILING_H
