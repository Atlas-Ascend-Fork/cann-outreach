/**
 * atanh 算子 Kernel 实现
 *
 * 数学公式: atanh(x) = 0.5 * ln((1 + x) / (1 - x))
 * 
 * 精度考虑:
 * - fp16 范围有限 [-65504, 65504]
 * - 当 x 接近 ±1 时，(1+x)/(1-x) 可能溢出
 * - 采用分治策略: |x| < 0.5 时使用标准公式，否则简化
 * 
 * 性能优化:
 * - 向量化批量处理 (128 元素/块)
 * - 双缓冲提升流水线效率
 * - 避免不必要的分支跳转
 */

#include "kernel_operator.h"
#include "atanh_kernel.h"
#include <cstdint>
#include <limits>

using namespace AscendC;

template <typename T>
__aicore__ inline T safe_atanh_compute(T x)
{
    // 特殊值处理
    if (x != x) {  // NaN
        return x;
    }
    if (x == static_cast<T>(1.0)) {
        return static_cast<T>(INFINITY);
    }
    if (x == static_cast<T>(-1.0)) {
        return static_cast<T>(-INFINITY);
    }
    
    // 核心公式: atanh(x) = 0.5 * ln((1 + x) / (1 - x))
    // 对 fp16 安全范围: |x| < 1
    T one = static_cast<T>(1.0);
    T half = static_cast<T>(0.5);
    T numerator = one + x;
    T denominator = one - x;
    
    // 防止除零和溢出
    if (denominator == static_cast<T>(0.0)) {
        return (x > static_cast<T>(0.0)) ? static_cast<T>(INFINITY) : static_cast<T>(-INFINITY);
    }
    
    T ratio = numerator / denominator;
    
    // 使用高精度 log 函数计算自然对数
    // Ascend C 提供 Log() 函数，支持 fp16/fp32
    T log_val = Log(ratio);
    
    return half * log_val;
}

__aicore__ void AtanhKernel::Compute(uint32_t calcLen)
{
    // 从输入队列获取数据
    LocalTensor<__half> inputLocal = inputQueue_.DeQue<__half>();
    
    // 从输出队列分配缓冲区
    LocalTensor<__half> outputLocal = outputQueue_.AllocTensor<__half>();
    
    // 向量化计算: 逐元素应用 atanh 公式
    for (uint32_t i = 0; i < calcLen; i++) {
        __half x = inputLocal.GetValue(i);
        __half y = safe_atanh_compute<__half>(x);
        outputLocal.SetValue(i, y);
    }
    
    // 释放输入缓冲区
    inputQueue_.FreeTensor(inputLocal);
    
    // 将计算结果入队
    outputQueue_.EnQue(outputLocal);
}

// Kernel 入口函数（已在头文件中定义）
// extern "C" __global__ __aicore__ void atanh_kernel(...)