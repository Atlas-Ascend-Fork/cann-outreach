/**
 * Gcd123 算子 Host 侧公共工具函数
 */
#ifndef GCD123_HOST_UTIL_H
#define GCD123_HOST_UTIL_H

#include <cstdint>

namespace gcd123 {

// 向上取整除法（要求 b > 0）
inline uint32_t CeilDiv(uint32_t a, uint32_t b) {
    return (a + b - 1) / b;
}

}  // namespace gcd123

#endif  // GCD123_HOST_UTIL_H
