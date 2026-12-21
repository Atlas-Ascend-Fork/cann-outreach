/**
 * gcd123_tiling.h —— gcd123 算子 Host 侧 Tiling 定义
 *
 * 功能: 定义算子的 Tiling 参数结构体及广播计算逻辑
 * 说明: Host 侧在算子执行前调用 Tiling 函数，计算 shape 广播、分块策略等，
 *       并将结果传递给 Kernel 侧使用。
 */

#ifndef GCD123_TILING_H
#define GCD123_TILING_H

#include <cstdint>

namespace AscendC {

// Tiling 参数结构体（与 op_kernel/gcd123_kernel.h 中的定义保持一致）
struct Gcd123Tiling {
    uint32_t inputCount;      // 输入数量，固定为 2
    uint32_t outputCount;     // 输出数量，固定为 1
    uint32_t inputShape[4];   // self 的 shape [N4, N3, N2, N1]
    uint32_t otherShape[4];   // other 的 shape [N4, N3, N2, N1]
    uint32_t outputShape[4];  // 广播后的 shape
    uint32_t totalElements;   // 输出元素总数
};

/**
 * 计算两个 shape 的广播结果
 * @param shape1   第一个 shape（4 维）
 * @param shape2   第二个 shape（4 维）
 * @param outShape 输出 shape（广播后）
 * @return true 若广播成功，false 若 shape 不兼容
 *
 * 广播规则:
 *   - 两个 shape 从右向左逐维度对齐
 *   - 若某维度相等，或其中一方为 1，则该维度可广播
 *   - 广播后该维度取两方最大值
 */
inline bool broadcast_shape_4d(
    const uint32_t shape1[4],
    const uint32_t shape2[4],
    uint32_t outShape[4]
) {
    for (int d = 0; d < 4; ++d) {
        uint32_t s1 = shape1[d];
        uint32_t s2 = shape2[d];
        if (s1 == s2) {
            outShape[d] = s1;
        } else if (s1 == 1) {
            outShape[d] = s2;
        } else if (s2 == 1) {
            outShape[d] = s1;
        } else {
            // 维度不兼容，广播失败
            return false;
        }
    }
    return true;
}

/**
 * 计算 shape 的元素总数
 * @param shape 4 维 shape
 * @return 元素总数
 */
inline uint32_t calc_total_elements(const uint32_t shape[4]) {
    uint32_t total = 1;
    for (int d = 0; d < 4; ++d) {
        total *= shape[d];
    }
    return total;
}

/**
 * gcd123 算子 Tiling 函数（由框架调用）
 * @param self_shape   输入 self 的 shape（4 维）
 * @param other_shape  输入 other 的 shape（4 维）
 * @param tiling     输出 Tiling 参数
 * @return 0 表示成功，非 0 表示失败
 */
inline int32_t gcd123_tiling_func(
    const uint32_t self_shape[4],
    const uint32_t other_shape[4],
    Gcd123Tiling* tiling
) {
    // 初始化基本参数
    tiling->inputCount = 2;
    tiling->outputCount = 1;

    // 复制输入 shape
    for (int d = 0; d < 4; ++d) {
        tiling->inputShape[d] = self_shape[d];
        tiling->otherShape[d] = other_shape[d];
    }

    // 计算广播后的输出 shape
    if (!broadcast_shape_4d(self_shape, other_shape, tiling->outputShape)) {
        // shape 不兼容，返回错误
        return -1;
    }

    // 计算输出元素总数
    tiling->totalElements = calc_total_elements(tiling->outputShape);

    return 0;  // 成功
}

}  // namespace AscendC

#endif  // GCD123_TILING_H
