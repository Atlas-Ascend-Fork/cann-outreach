#ifndef RELU_KERNEL_H
#define RELU_KERNEL_H

#include "kernel_operator.h"

using namespace AscendC;

class ReluKernel {
public:
    ReluKernel() = default;
    ~ReluKernel() = default;

    __aicore__ inline void Compute(__gm__ half *dst, __gm__ half *src, uint32_t repeatTimes, uint32_t dstStride, uint32_t srcStride);
};

template <typename T>
__aicore__ inline void ReluKernel::Compute(__gm__ T *dst, __gm__ T *src, uint32_t repeatTimes, uint32_t dstStride, uint32_t srcStride)
{
    for (uint32_t i = 0; i < repeatTimes; i++) {
        dst[i] = src[i] > 0 ? src[i] : static_cast<T>(0);
    }
}

#endif // RELU_KERNEL_H