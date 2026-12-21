/**
 * add_custom 算子 Kernel 侧公共定义
 *
 * 算子功能：对两个输入张量 x、y 执行逐元素加法，z = x + y
 * 约束：x、y、z 均为 2 维张量，形状 [N2, N1]（ND 格式连续排布），
 *       数据类型 float16，输入输出满足 x == y == z（支持原地复用输出缓冲）。
 */
#ifndef ADD_CUSTOM_KERNEL_H_
#define ADD_CUSTOM_KERNEL_H_

#include "kernel_operator.h"

namespace AddCustom {
    // 单核单次搬运的元素个数（fp16 按 2 字节计）：
    // 512 元素 * 2 字节 = 1024 字节，为 32 字节对齐的整数倍，满足 AI Core 对齐要求
    constexpr uint32_t ADD_CUSTOM_BASE_ELTS = 512;

    // 三级缓冲：rawIn0(rawIn1) 输入级 -> calcIn0(calcIn1) 计算级 -> 输出级
    constexpr uint32_t ADD_CUSTOM_BUFFER_NUM = 6;
    constexpr uint32_t ADD_CUSTOM_PIPE_BUF_NUM = 2;   // 输入双缓冲，输入/计算流水
    constexpr uint32_t ADD_CUSTOM_OUT_BUF_NUM = 2;    // 输出双缓冲，计算/存储流水
} // namespace AddCustom

#endif // ADD_CUSTOM_KERNEL_H_
