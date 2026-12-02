/**
 * @file    inplace_rsqrt_tiling.h
 * @brief   inplace_rsqrt 算子 host 侧 Tiling API
 *
 * 由算子框架在 host 侧调用 TilingEntry，将输入张量形状 [N4, N3, N2, N1]
 * 计算出的元素总数 size 写入 InplaceRsqrtTilingData，再随算子下发给 kernel。
 * 原位算子输入即输出，无需额外输出 shape 计算。
 *
 * 注意：CANN 不同版本的 host tiling 基类接口略有差异，以下按常用
 * optiling 模板风格编写；如本地 toolkit 版本接口不一致，仅需调整
 * 取形状的方式，size 的填充逻辑不变。
 */
#ifndef INPLACE_RSQRT_TILING_H
#define INPLACE_RSQRT_TILING_H

#include <cstdint>

#include "tiling_base.h"
#include "inplace_rsqrt_tiling_data.h"

namespace optiling {

/**
 * @brief 计算 tiling：size = N4 * N3 * N2 * N1
 * @param node   当前算子节点
 * @param tiling 框架分配的 tiling 内存
 */
template <typename T>
static void InplaceRsqrtTiling(const CNode *node, T *tiling)
{
    InplaceRsqrtTilingData *customTiling = (InplaceRsqrtTilingData *)tiling;

    // 取输入 0（self，原位）的形状，约定为 4 维 [N4, N3, N2, N1]
    uint32_t n4 = node->x().shape(0).dim(0);
    uint32_t n3 = node->x().shape(0).dim(1);
    uint32_t n2 = node->x().shape(0).dim(2);
    uint32_t n1 = node->x().shape(0).dim(3);

    customTiling->size = n4 * n3 * n2 * n1;
}

}  // namespace optiling

/**
 * @brief 框架调用的 tiling 入口
 */
template <typename T>
void TilingEntry(const CNode *node, T *tiling)
{
    optiling::InplaceRsqrtTiling<T>(node, tiling);
}

#endif  // INPLACE_RSQRT_TILING_H
