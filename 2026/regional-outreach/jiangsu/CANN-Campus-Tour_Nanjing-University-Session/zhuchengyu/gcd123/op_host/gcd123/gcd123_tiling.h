/**
 * @file gcd123_tiling.h
 * @brief gcd123 算子的 tiling 数据结构与公共工具（Host / Kernel 共享）。
 *
 * 本头文件在 Host 侧 (gcd123_tiling.cpp / gcd123_def.cpp) 与
 * Kernel 侧 (gcd123_kernel.cpp) 共同使用，保证两侧的 tiling
 * 内存布局完全一致。
 */
#ifndef GCD123_TILING_H
#define GCD123_TILING_H

#include <cstdint>
#include <vector>

namespace gcd123 {

/**
 * @brief 4 维形状描述，维度顺序为 (N4, N3, N2, N1)。
 */
struct Gcd123Shape4D {
    uint32_t dim4 = 0;
    uint32_t dim3 = 0;
    uint32_t dim2 = 0;
    uint32_t dim1 = 0;

    Gcd123Shape4D() = default;
    Gcd123Shape4D(uint32_t d4, uint32_t d3, uint32_t d2, uint32_t d1)
        : dim4(d4), dim3(d3), dim2(d2), dim1(d1) {}

    /** @return 元素总数 */
    uint32_t Count() const { return dim4 * dim3 * dim2 * dim1; }
};

/**
 * @brief gcd123 的 tiling 数据。
 *
 * 由 Host 侧 Gcd123GenerateTiling 填充，Kernel 侧按 AI Core 切分后使用。
 * 注意：本结构体通过 memcpy 在 GM 与 UB 之间搬运，请勿加入指针 / 虚函数等
 * 非平凡成员，保持“可平凡拷贝 (trivially copyable)”特性。
 */
struct Gcd123TilingData {
    /** 输出（广播后）形状 */
    Gcd123Shape4D outShape;
    /** 输入 self 的形状 */
    Gcd123Shape4D selfShape;
    /** 输入 other 的形状 */
    Gcd123Shape4D otherShape;
    /** 输出元素总数 */
    uint32_t outTotalCount = 0;
    /** 参与计算的 AI Core 数量（Kernel 侧据此切分） */
    uint32_t coreCount = 1;
};

/**
 * @brief 计算两个 4 维形状（{d4,d3,d2,d1}）的 NumPy 风格广播形状。
 * @param a   形状 a（4 维）
 * @param b   形状 b（4 维）
 * @param out 广播结果（4 维），成功时写入
 * @return 可广播返回 true，否则返回 false
 */
inline bool BroadcastShape4D(const std::vector<int64_t> &a,
                             const std::vector<int64_t> &b,
                             std::vector<int64_t> &out)
{
    out.assign(4, 0);
    if (a.size() != 4 || b.size() != 4) {
        return false;  // 仅支持 4 维
    }
    for (int i = 0; i < 4; ++i) {
        const int64_t ai = a[i];
        const int64_t bi = b[i];
        if (ai == bi) {
            out[i] = ai;
        } else if (ai == 1) {
            out[i] = bi;
        } else if (bi == 1) {
            out[i] = ai;
        } else {
            return false;  // 该维不可广播
        }
    }
    return true;
}

}  // namespace gcd123

#endif  // GCD123_TILING_H
