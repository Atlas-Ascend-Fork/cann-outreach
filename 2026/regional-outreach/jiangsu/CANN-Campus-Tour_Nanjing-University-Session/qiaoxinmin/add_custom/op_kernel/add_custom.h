/**
 * @file add_custom.h
 * @brief add_custom 算子的 Kernel 侧类定义
 *
 * 定义 AddCustomKernel 类，封装逐元素加法的核心逻辑。
 * 该类使用 Ascend C 框架，通过 TPipe 管理内存，
 * 使用 TQue 管理输入输出队列，使用 Add 指令执行向量加法。
 */
#ifndef ADD_CUSTOM_KERNEL_H
#define ADD_CUSTOM_KERNEL_H

#include "kernel_operator.h"

namespace opkernel {

/**
 * @class AddCustomKernel
 * @brief add_custom 算子的核心计算类
 *
 * 该类实现 z = x + y 的逐元素加法。
 * - 输入：x, y（float16，形状 [N2, N1]）
 * - 输出：z（float16，形状 [N2, N1]）
 * - 分块策略：按行分块，每块处理 ROW_PER_BLOCK 行，
 *   每行处理 COL_PER_BLOCK 列，在 UB 容量内循环。
 */
class AddCustomKernel {
public:
    /**
     * @brief 构造函数
     */
    __aicore__ inline AddCustomKernel() {}

    /**
     * @brief 初始化函数
     *
     * 设置全局内存（GM）缓冲区、分配 Unified Buffer（UB）空间、
     * 初始化输入输出队列。
     *
     * @param xGm  输入 x 的 GM 地址
     * @param yGm  输入 y 的 GM 地址
     * @param zGm  输出 z 的 GM 地址
     * @param totalRow  总行数 N2
     * @param totalCol  总列数 N1
     */
    __aicore__ inline void Init(GM_ADDR xGm, GM_ADDR yGm, GM_ADDR zGm,
                               uint32_t totalRow, uint32_t totalCol);

    /**
     * @brief 主处理函数
     *
     * 执行逐元素加法：从 GM 加载数据到 UB，执行向量加法，
     * 将结果写回 GM。按分块循环处理所有数据。
     */
    __aicore__ inline void Process();

private:
    /**
     * @brief 单块计算函数
     *
     * 处理一块数据的加载、计算和输出。
     *
     * @param blockIdx 当前块索引
     */
    __aicore__ inline void ComputeBlock(uint32_t blockIdx);

private:
    AscendC::TPipe pipe;                                    ///< 内存管理管道
    AscendC::TQue<AscendC::TPosition::VECIN, 1> queueX;     ///< 输入 x 队列
    AscendC::TQue<AscendC::TPosition::VECIN, 1> queueY;     ///< 输入 y 队列
    AscendC::TQue<AscendC::TPosition::VECOUT, 1> queueZ;    ///< 输出 z 队列

    uint32_t totalRow_;       ///< 总行数
    uint32_t totalCol_;       ///< 总列数
    uint32_t blockSize_;     ///< 每块处理的元素数（UB 容量限制）
    uint32_t blockNum_;      ///< 总分块数
};

}  // namespace opkernel

#endif  // ADD_CUSTOM_KERNEL_H