/**
 * gcd123_kernel.h —— gcd123 算子 Kernel 侧头文件
 * 功能: 计算两个输入张量逐元素的最大公约数（GCD），支持广播
 * 输入: self [N4, N3, N2, N1], other [N4, N3, N2, N1]（可广播）
 * 输出: out  —— 广播后的形状，数据类型 float16
 */

#ifndef GCD123_KERNEL_H
#define GCD123_KERNEL_H

#include "kernel_operator.h"
#include "lib/c_utils.h"

namespace AscendC {

// Tiling 参数结构体（由 Host 侧计算并传递给 Kernel）
struct Gcd123Tiling {
    uint32_t inputCount;     // 输入数量，固定为 2
    uint32_t outputCount;    // 输出数量，固定为 1
    uint32_t inputShape[4];   // self 的 shape [N4, N3, N2, N1]
    uint32_t otherShape[4];   // other 的 shape [N4, N3, N2, N1]
    uint32_t outputShape[4];  // 广播后的 shape
    uint32_t totalElements;   // 输出元素总数
};

/**
 * gcd123 Kernel 入口函数
 * @param self   输入张量 self 的 GM 地址
 * @param other  输入张量 other 的 GM 地址
 * @param out    输出张量 out 的 GM 地址
 * @param tiling Tiling 参数（包含 shape、元素数等）
 */
__global__ __vector__ __aicore__ void gcd123_kernel(
    __gm__ half* self,
    __gm__ half* other,
    __gm__ half* out,
    __gm__ Gcd123Tiling* tiling
);

}  // namespace AscendC

#endif  // GCD123_KERNEL_H
