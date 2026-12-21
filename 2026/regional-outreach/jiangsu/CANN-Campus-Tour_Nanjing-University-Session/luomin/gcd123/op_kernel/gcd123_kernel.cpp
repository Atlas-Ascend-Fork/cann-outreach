/**
 * gcd123_kernel.cpp —— gcd123 算子 Kernel 侧实现
 *
 * 功能: 计算两个 float16 张量逐元素的最大公约数（GCD），支持广播
 * 算法: 采用 Euclidean 算法（辗转相除法）迭代求 GCD
 * 输入: self [N4, N3, N2, N1], other [N4, N3, N2, N1]（形状满足广播关系）
 * 输出: out  —— 广播后的形状，float16
 *
 * 说明: 本文件为 Ascend C Kernel 代码，需使用 CANN 编译器（clang）编译，
 *       生成 .so 后由 aclnn/op graph 加载执行。
 */

#include "gcd123_kernel.h"
#include "kernel_operator.h"
#include "lib/c_utils.h"

using namespace AscendC;

namespace AscendC {

/**
 * 计算两个数的最大公约数（Euclidean 算法）
 * @param a 被除数
 * @param b 除数
 * @return GCD(a, b)
 */
static inline half gcd_impl(half a, half b) {
    // 处理边界情况：0 与任何数的 GCD 为另一个数
    if (a == 0.0h) return b;
    if (b == 0.0h) return a;

    // 确保 a >= b，便于迭代
    if (a < b) {
        half tmp = a;
        a = b;
        b = tmp;
    }

    // Euclidean 算法：辗转相除
    half r = a - b * (a / b);  // 取余（half 精度下等效于 fmod）
    while (r != 0.0h) {
        a = b;
        b = r;
        r = a - b * (a / b);
    }
    return b;
}

/**
 * gcd123 Kernel 主函数
 * 逐元素计算 self 与 other 的 GCD，结果写入 out
 * 支持广播：若某维度尺寸为 1，则沿该维度广播
 */
__global__ __vector__ __aicore__ void gcd123_kernel(
    __gm__ half* self,
    __gm__ half* other,
    __gm__ half* out,
    __gm__ Gcd123Tiling* tiling
) {
    // 读取 tiling 参数
    Gcd123Tiling t;
    DataCopy(t, tiling, sizeof(Gcd123Tiling));

    uint32_t total = t.totalElements;
    uint32_t self_shape[4] = {0};
    uint32_t other_shape[4] = {0};
    uint32_t out_shape[4] = {0};

    // 复制 shape 到本地
    for (int i = 0; i < 4; ++i) {
        self_shape[i] = t.inputShape[i];
        other_shape[i] = t.otherShape[i];
        out_shape[i] = t.outputShape[i];
    }

    // 逐元素处理（线性索引）
    for (uint32_t idx = 0; idx < total; ++idx) {
        // 将线性索引转换为各维度坐标（ND 格式，行主序）
        uint32_t coords[4];
        uint32_t rem = idx;
        for (int d = 3; d >= 0; --d) {
            coords[d] = rem % out_shape[d];
            rem /= out_shape[d];
        }

        // 计算 self 和 other 的索引（处理广播：尺寸为 1 的维度索引为 0）
        uint32_t self_idx = 0;
        uint32_t other_idx = 0;
        uint32_t stride = 1;
        for (int d = 3; d >= 0; --d) {
            uint32_t self_coord = (self_shape[d] == 1) ? 0 : coords[d];
            uint32_t other_coord = (other_shape[d] == 1) ? 0 : coords[d];
            self_idx += self_coord * stride;
            other_idx += other_coord * stride;
            stride *= out_shape[d];
        }

        // 计算 GCD 并写入输出
        half a = self[self_idx];
        half b = other[other_idx];
        out[idx] = gcd_impl(a, b);
    }
}

}  // namespace AscendC
