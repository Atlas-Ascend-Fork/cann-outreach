/**
 * add_custom_cpu.h
 * add_custom 算子 AI CPU 回退实现头文件。
 */
#ifndef ADD_CUSTOM_CPU_H_
#define ADD_CUSTOM_CPU_H_

#include "aicpu_kernel.h"

namespace add_custom {

class AddCustomCpuKernel : public AicpuOpKernel {
public:
    AddCustomCpuKernel();
    ~AddCustomCpuKernel() override;

    // 初始化（CPU 实现无额外状态）。
    AicpuStatus Init(const AicpuOpContext &ctx) override;

    // 执行 z = x + y（float16，ND）。
    AicpuStatus Process(const AicpuOpContext &ctx) override;
};

} // namespace add_custom

#endif // ADD_CUSTOM_CPU_H_