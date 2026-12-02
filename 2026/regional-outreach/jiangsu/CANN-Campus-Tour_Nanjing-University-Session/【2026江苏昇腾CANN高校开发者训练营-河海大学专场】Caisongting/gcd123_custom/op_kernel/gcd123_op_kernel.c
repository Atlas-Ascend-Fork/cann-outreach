/**
 * @file    gcd123_op_kernel.c
 * @brief   Ascend C 实现：gcd123 最大公约数算子
 *
 * 算子定义：
 *   - 名称        : gcd123
 *   - 功能        : out = gcd(self, other)，逐元素求最大公约数
 *   - 输入        : self, other  两个 4 维张量 [N4, N3, N2, N1]，
 *                   float16(half)，ND 格式，二者满足 broadcast 关系
 *   - 输出        : out          broadcast 后的 shape [N4, N3, N2, N1]，
 *                   float16(half)，ND 格式
 *
 * 实现说明：
 *   - self 与 other 的 shape 满足 broadcast 关系（从右往左逐维比较，
 *     维度相等或其中一方为 1）。host tiling 计算输出元素总数以及
 *     self/other 每维的元素步长（size 为 1 的维度步长记 0 表示广播）。
 *   - kernel 将输出的线性索引分解为 4 维坐标，再按各输入的 stride
 *     还原其线性偏移，实现任意 broadcast 组合的正确索引。
 *   - GCD 按整数值计算：先把 half 取整（四舍五入，按绝对值处理），
 *     再用欧几里得辗转相除法求最大公约数，结果转回 half 写出。
 *     gcd(a, 0) = a；结果始终非负。
 *   - 广播 + 逐元素索引场景使用标量读写（__gm__ 指针直接访问），
 *     保证任意 broadcast 形状均正确；向量化的分块写法需对齐且同形，
 *     不适用于一般 broadcast。
 */
#include "kernel_operator.h"
#include "gcd123_tiling_data.h"

using namespace AscendC;

/**
 * @brief 按绝对值取整：half -> int32（四舍五入）
 */
__aicore__ inline int32_t HalfToInt(half v)
{
    float f = (float)v;
    float af = f < 0.0f ? -f : f;
    int32_t i = (int32_t)(af + 0.5f);
    return f < 0.0f ? -i : i;
}

/**
 * @brief 欧几里得辗转相除法求最大公约数，结果非负
 */
__aicore__ inline int32_t GcdInt(int32_t a, int32_t b)
{
    if (a < 0) a = -a;
    if (b < 0) b = -b;
    while (b != 0) {
        int32_t t = a % b;
        a = b;
        b = t;
    }
    return a;  // gcd(a, 0) = a
}

__aicore__ inline void Gcd123Kernel(__gm__ half *self, __gm__ half *other,
                                    __gm__ half *out, Gcd123TilingData *tiling)
{
    const uint32_t n4 = tiling->outShape[0];
    const uint32_t n3 = tiling->outShape[1];
    const uint32_t n2 = tiling->outShape[2];
    const uint32_t n1 = tiling->outShape[3];

    for (uint32_t i4 = 0; i4 < n4; ++i4) {
        for (uint32_t i3 = 0; i3 < n3; ++i3) {
            for (uint32_t i2 = 0; i2 < n2; ++i2) {
                for (uint32_t i1 = 0; i1 < n1; ++i1) {
                    // 输出线性偏移
                    uint32_t outOff = (((i4 * n3 + i3) * n2 + i2) * n1) + i1;

                    // 各输入按 stride 还原广播后的线性偏移（stride 0 = 广播维）
                    uint32_t sOff = i4 * tiling->selfStride[0] + i3 * tiling->selfStride[1] +
                                    i2 * tiling->selfStride[2] + i1 * tiling->selfStride[3];
                    uint32_t oOff = i4 * tiling->otherStride[0] + i3 * tiling->otherStride[1] +
                                    i2 * tiling->otherStride[2] + i1 * tiling->otherStride[3];

                    int32_t a = HalfToInt(self[sOff]);
                    int32_t b = HalfToInt(other[oOff]);

                    out[outOff] = (half)((float)GcdInt(a, b));
                }
            }
        }
    }
}

/**
 * @brief 算子入口
 * @param self  输入张量 [N4, N3, N2, N1]（broadcast 前），float16
 * @param other 输入张量（与 self 满足 broadcast 关系），float16
 * @param out   输出张量 broadcast 后 shape，float16
 */
extern "C" __global__ void gcd123(__gm__ half *self, __gm__ half *other, __gm__ half *out)
{
    Gcd123TilingData *tiling = (Gcd123TilingData *)GetTilingParam();
    Gcd123Kernel(self, other, out, tiling);
}
