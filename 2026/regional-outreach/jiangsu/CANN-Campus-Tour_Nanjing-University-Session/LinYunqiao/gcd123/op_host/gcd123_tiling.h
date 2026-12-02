/**
 * @file gcd123_tiling.h
 * @brief gcd123 算子 Tiling 数据结构定义
 */
#ifndef OP_HOST_GCD123_TILING_H
#define OP_HOST_GCD123_TILING_H

#include <cstdint>

#include "register/tiling_base.h"

namespace optiling {

constexpr uint32_t GCD123_DIM_NUM = 4;  // 输入输出均为 4 维 [N4, N3, N2, N1]

/**
 * @brief gcd123 算子 Tiling 数据
 *
 * 基类 TilingData（register/tiling_base.h）由框架自动填充输入/输出张量信息
 * （shape、bytes 等）以及本次算子实例分配到的 AI Core 数；派生类字段由
 * ComputeTilingGcd123 填充。继承保证基类字段位于内存布局头部、自定义字段紧随其后。
 */
struct TilingGcd123 : public TilingData {
    uint32_t outShape[GCD123_DIM_NUM]{0};    /**< Broadcast 后的输出 shape */
    int64_t selfStride[GCD123_DIM_NUM]{0};   /**< self 各维步长（元素数），0 表示该维广播 */
    int64_t otherStride[GCD123_DIM_NUM]{0};  /**< other 各维步长（元素数），0 表示该维广播 */
    uint64_t outTotalCount{0};               /**< 输出元素总数 */
    uint32_t blockNum{0};                    /**< 参与运算的 AI Core 数 */
    uint64_t perCoreCount{0};                /**< 每个 AI Core 处理的元素数（向上取整） */
    uint64_t lastCoreCount{0};               /**< 最后一个 AI Core 实际处理的元素数 */
};

/**
 * @brief Tiling 计算入口（Host 侧构图期间由框架调用）
 * @param tilingee Tiling 数据地址（TilingGcd123*）
 * @return true: 成功; false: 失败
 */
bool ComputeTilingGcd123(void *tilingee);

}  // namespace optiling

#endif  // OP_HOST_GCD123_TILING_H
