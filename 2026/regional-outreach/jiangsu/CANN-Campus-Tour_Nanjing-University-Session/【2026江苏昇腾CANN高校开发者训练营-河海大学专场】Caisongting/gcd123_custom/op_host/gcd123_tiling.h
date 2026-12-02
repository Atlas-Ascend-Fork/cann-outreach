/**
 * @file    gcd123_tiling.h
 * @brief   gcd123 算子 host 侧 Tiling API
 *
 * 由算子框架在 host 侧调用 TilingEntry，计算：
 *   1. 输出 shape：self 与 other 按维度逐维取 max（broadcast 规则）；
 *   2. self/other 每维元素步长：该维 size 为 1 时记 0（广播维），
 *      否则记其后缀乘积（ND 连续内存行主序）。
 * 结果写入 Gcd123TilingData，随算子下发给 kernel。
 *
 * 注意：CANN 不同版本的 host tiling 基类接口略有差异，以下按常用
 * optiling 模板风格编写；如本地 toolkit 版本接口不一致，仅需调整
 * 取形状的方式，broadcast/stride 计算逻辑不变。
 */
#ifndef GCD123_TILING_H
#define GCD123_TILING_H

#include <cstdint>

#include "tiling_base.h"
#include "gcd123_tiling_data.h"

namespace optiling {

/**
 * @brief 计算 tiling：输出 shape 与各输入的 broadcast strides
 * @param node   当前算子节点
 * @param tiling 框架分配的 tiling 内存
 */
template <typename T>
static void Gcd123Tiling(const CNode *node, T *tiling)
{
    Gcd123TilingData *customTiling = (Gcd123TilingData *)tiling;

    // 取两个输入的 4 维形状，约定不足 4 维的部分按 size=1 补齐
    uint32_t selfShape[4], otherShape[4];
    for (int i = 0; i < 4; ++i) {
        selfShape[i]  = node->x().shape(0).dim(i);
        otherShape[i] = node->x().shape(1).dim(i);
    }

    // 输出 shape：逐维取 max；stride：该维 size 为 1 时记 0（广播），
    // 否则为后缀乘积（ND 行主序）
    uint32_t suffix = 1;
    for (int i = 3; i >= 0; --i) {
        uint32_t outDim = selfShape[i] > otherShape[i] ? selfShape[i] : otherShape[i];
        customTiling->outShape[i] = outDim;

        customTiling->selfStride[i]  = (selfShape[i]  == 1) ? 0 : suffix;
        customTiling->otherStride[i] = (otherShape[i] == 1) ? 0 : suffix;

        suffix *= outDim;
    }
}

}  // namespace optiling

/**
 * @brief 框架调用的 tiling 入口
 */
template <typename T>
void TilingEntry(const CNode *node, T *tiling)
{
    optiling::Gcd123Tiling<T>(node, tiling);
}

#endif  // GCD123_TILING_H
