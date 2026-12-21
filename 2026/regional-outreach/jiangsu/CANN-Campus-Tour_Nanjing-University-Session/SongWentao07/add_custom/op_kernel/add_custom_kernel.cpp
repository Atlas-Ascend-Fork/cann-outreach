/**
 * @file add_custom_kernel.cpp
 * @brief add_custom 算子 Kernel 侧主实现
 * 
 * 该文件实现 add_custom 算子的 Kernel 侧入口函数，包括：
 * 1. Kernel 入口函数定义
 * 2. 数据加载和存储
 * 3. 调用计算核心逻辑
 */

#include "add_custom_kernel.h"
#include "add_custom_tiling.h"
#include "kernel_operator.h"

using namespace AscendC;

/**
 * @brief add_custom 算子 Kernel 入口函数
 * 
 * 这是每个 AI Core 上执行的入口点。
 * 
 * 参数说明：
 * - xGlobal: 输入张量 x 在 Global Memory 中的地址
 * - yGlobal: 输入张量 y 在 Global Memory 中的地址
 * - zGlobal: 输出张量 z 在 Global Memory 中的地址
 * - tiling: Tiling 参数结构体
 */
extern "C" __global__ __aicore__ void add_custom_kernel(
    __half* xGlobal,
    __half* yGlobal,
    __half* zGlobal,
    AddCustomTiling tiling
)
{
    // 1. 初始化 Kernel 对象
    AddCustomKernel::AddCustomKernel<true> kernel(0);
    
    // 2. 初始化参数（从 Tiling 结构读取）
    kernel.Init(tiling);
    
    // 3. 设置输入输出地址
    kernel.SetInput(xGlobal, yGlobal);
    kernel.SetOutput(zGlobal);
    
    // 4. 执行计算
    kernel.Process();
}

/**
 * @brief add_custom 算子 Kernel 注册函数
 * 
 * 该函数用于注册 Kernel 到框架，指定：
 * - Kernel 名称
 * - Kernel 入口函数
 * - 适用的硬件平台
 */
extern "C" void RegisterAddCustomKernel(void)
{
    // 注册 Kernel 信息
    KernelInfo info;
    info.name = "add_custom";
    info.entry = add_custom_kernel;
    info.arch = ASCEND_310P;  // 支持 Ascend 310P 平台
    
    // 调用注册接口
    RegisterKernel(info);
}