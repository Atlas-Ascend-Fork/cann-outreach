/**
 * @file gcd123_math.h
 * @brief gcd123 算子共享逻辑（纯 C++，不依赖 CANN）
 *
 * 本文件定义 gcd123 算子的核心算法逻辑，被以下三处共享，保证"被测代码 == 交付代码"：
 *   1. op_kernel/gcd123_kernel.cpp —— 设备侧核函数调用；
 *   2. op_host/gcd123.cpp         —— Host 侧 Tiling 使用 TilingData 布局；
 *   3. test/gcd123_logic_test.cpp —— 无 CANN 依赖的纯 C++ 单元测试直接编译本文件。
 *
 * 算子语义（float16 输入下的最大公约数）：
 *   out = gcd( trunc(self), trunc(other) )
 *   - 先取输入浮点数的整数部分（向零截断），再取绝对值，按欧几里得算法求最大公约数；
 *   - gcd(0, 0) 定义为 0；gcd(0, b) = gcd(b, 0) = |b|；
 *   - NaN 输入按 0 处理；±inf 输入钳位到 float16 有限极值 ±65504 后再取整。
 */
#ifndef GCD123_MATH_H
#define GCD123_MATH_H

#include <cstdint>

#ifdef __cplusplus
extern "C" {
#endif

/* ========================================================================== */
/* Tiling 数据布局（Host 与 Device 必须保持一致：字段顺序、类型、数量）        */
/* 维度统一按 [N1, N2, N3, N4] 存储，N1 为最内维（shape 为 [N4, N3, N2, N1]）   */
/* ========================================================================== */
struct Gcd123TilingData
{
    uint32_t outSize; /* 输出总元素数（broadcast 后 N4*N3*N2*N1） */
    uint32_t outN1;
    uint32_t outN2;
    uint32_t outN3;
    uint32_t outN4;
    uint32_t selfN1;
    uint32_t selfN2;
    uint32_t selfN3;
    uint32_t selfN4;
    uint32_t otherN1;
    uint32_t otherN2;
    uint32_t otherN3;
    uint32_t otherN4;
};

/* ========================================================================== */
/* 标量工具函数                                                                */
/* ========================================================================== */

/* float16 有限值的极值为 65504（0x7BFF） */
#define GCD123_HALF_MAX 65504.0f

/**
 * 把输入浮点值规整到 static_cast<int32_t> 良定义（无 UB）的范围内。
 * - NaN        -> 0
 * - +inf / 超上界 -> +65504
 * - -inf / 超下界 -> -65504
 * （float16 的有限值域本身就在 [-65504, 65504] 内，此处同时兜底异常输入）
 */
static inline float Gcd123Sanitize(float v)
{
    if (v != v) {
        return 0.0f; /* NaN 按 0 处理 */
    }
    if (v > GCD123_HALF_MAX) {
        return GCD123_HALF_MAX;
    }
    if (v < -GCD123_HALF_MAX) {
        return -GCD123_HALF_MAX;
    }
    return v;
}

/**
 * 标量欧几里得算法求最大公约数（输入为任意 int32，内部先取绝对值）。
 * 约定 gcd(0, 0) = 0。
 */
static inline int32_t Gcd123ScalarGcd(int32_t a, int32_t b)
{
    if (a < 0) {
        a = -a;
    }
    if (b < 0) {
        b = -b;
    }
    while (b != 0) {
        int32_t r = a % b;
        a = b;
        b = r;
    }
    return a;
}

/**
 * 单元素 GCD 计算（float 域，供 kernel 在 half->float 转换后调用，
 * 结果保证是 [0, 65504] 内的整数，可直接转回 half）。
 */
static inline float Gcd123GcdValue(float a, float b)
{
    int32_t ia = static_cast<int32_t>(Gcd123Sanitize(a));
    int32_t ib = static_cast<int32_t>(Gcd123Sanitize(b));
    return static_cast<float>(Gcd123ScalarGcd(ia, ib));
}

/* ========================================================================== */
/* Broadcast 索引映射                                                          */
/* ========================================================================== */

/**
 * 4 维张量的行主序步长（最内维在前）。
 * 输入 shape [N4, N3, N2, N1] 时，元素 (i4, i3, i2, i1) 的线性下标为：
 *   i4 * s4 + i3 * s3 + i2 * s2 + i1 * s1
 * 其中 s1 = 1, s2 = N1, s3 = N1*N2, s4 = N1*N2*N3
 */
struct Gcd123Strides
{
    uint32_t s1;
    uint32_t s2;
    uint32_t s3;
    uint32_t s4;
};

static inline Gcd123Strides Gcd123MakeStrides(uint32_t n1, uint32_t n2, uint32_t n3, uint32_t n4)
{
    (void)n4; /* 步长仅依赖 n1..n3，n4 保留以维持 4 维对称接口 */
    Gcd123Strides st;
    st.s1 = 1u;
    st.s2 = n1;
    st.s3 = n1 * n2;
    st.s4 = n1 * n2 * n3;
    return st;
}

/**
 * 4 维 broadcast 索引映射：
 * 输出张量（shape [N4, N3, N2, N1]，行主序）线性下标 i，
 * 映射到某输入张量（shape [inN4, inN3, inN2, inN1]，每个维度为 1 或等于对应输出维）
 * 的线性下标。输入某维为 1 时，该维坐标折叠为 0（即沿该维复制）。
 *
 * 前置条件（Host 侧 TilingFunc / InferShape 已校验）：
 *   inNk == 1 || inNk == outNk, k = 1..4
 */
static inline uint32_t Gcd123MapIndex(uint32_t i,
                                      uint32_t outN1, uint32_t outN2, uint32_t outN3, uint32_t outN4,
                                      uint32_t inN1, uint32_t inN2, uint32_t inN3, uint32_t inN4,
                                      const Gcd123Strides &inStrides)
{
    (void)outN4; /* 最外维坐标 o4 = t / outN3，无需 outN4 取模，保留以维持 4 维对称接口 */
    /* 输出线性下标 -> 4 维坐标 (o4, o3, o2, o1)，o1 为最内维 */
    uint32_t o1 = i % outN1;
    uint32_t t = i / outN1;
    uint32_t o2 = t % outN2;
    t = t / outN2;
    uint32_t o3 = t % outN3;
    uint32_t o4 = t / outN3;

    /* broadcast：输入维度为 1 的坐标折叠为 0 */
    uint32_t i1 = (inN1 == 1u) ? 0u : o1;
    uint32_t i2 = (inN2 == 1u) ? 0u : o2;
    uint32_t i3 = (inN3 == 1u) ? 0u : o3;
    uint32_t i4 = (inN4 == 1u) ? 0u : o4;

    return i4 * inStrides.s4 + i3 * inStrides.s3 + i2 * inStrides.s2 + i1 * inStrides.s1;
}

/**
 * 判断两个维度是否满足 broadcast 关系（相等或其一为 1），并给出 broadcast 结果维。
 */
static inline int Gcd123BroadcastDim(uint32_t a, uint32_t b, uint32_t *out)
{
    if (a == b) {
        *out = a;
        return 1;
    }
    if (a == 1u) {
        *out = b;
        return 1;
    }
    if (b == 1u) {
        *out = a;
        return 1;
    }
    return 0;
}

#ifdef __cplusplus
}
#endif

#endif /* GCD123_MATH_H */
