/**
 * add_custom_kernel.h
 * add_custom 算子 Kernel 侧头文件。
 *
 * 数学公式：z = x + y
 * 输入/输出均为 2 维张量 [N2, N1]，float16，ND 格式。
 */
#ifndef ADD_CUSTOM_KERNEL_H_
#define ADD_CUSTOM_KERNEL_H_

#include "kernel_operator.h"

namespace AscendC {
namespace op {

// add_custom 算子 Kernel 实现类。
// 在 NPU 上执行逐元素加法，每次从 GM 读取 blockSize 个 FP16 元素，
// 计算后写回 GM。
class AddCustomKernel {
public:
    // 构造函数：初始化 Tensor 对象与队列。
    __aicore__ inline AddCustomKernel() = default;

    // 初始化入口（由 Kernel 框架调用）。
    // GMX: x 的 GlobalAddress（GM 地址）。
    // GMX: y 的 GlobalAddress。
    // GMX: z 的 GlobalAddress。
    // totalElems: 总元素数。
    // blockSize: 单核单次处理元素数。
    // coreNum: 核数。
    __aicore__ inline void Init(GM_ADDR GMX, GM_ADDR GMY, GM_ADDR GMZ,
                            uint32_t totalElems, uint32_t blockSize, uint32_t coreNum);

    // 主处理函数：单核循环执行 z = x + y。
    __aicore__ inline void Process();
};

} // namespace op
} // namespace AscendC

#endif // ADD_CUSTOM_KERNEL_H_