/**
 * add_custom 算子 Kernel 侧公共定义
 *
 * 算子功能: z = x + y（逐元素加法）
 * 约束:     x / y / z 均为 2 维张量, Shape 为 [N2, N1], 数据类型 float16, 数据格式 ND
 *
 * 本文件提供 Kernel 侧模板类与公共常量, 供 add_custom_kernel.cpp 使用。
 */

#ifndef ADD_CUSTOM_KERNEL_H
#define ADD_CUSTOM_KERNEL_H

#include "kernel_operator.h"

namespace AddCustom {

// Tile 配置常量（Host 侧 tiling 与 Kernel 侧需保持一致）
constexpr uint32_t ADD_CUSTOM_BASE_DEPTH = 3;           // 队列深度（输入/输出缓存均按此深度组织）
constexpr uint64_t ADD_CUSTOM_MAX_TILE_BYTES = 190 * 1024; // 单次搬运最大字节数（UB 单次搬运上限的保守值）

/**
 * Kernel 模板类：按 tile 从 GM 搬入 x / y，执行逐元素加法后将结果搬出到 z。
 * 模板参数 DT 为本算子唯一支持的 dtype（half / float16）。
 */
template <typename DT>
class KernelAddCustom {
public:
    ADDCUSTOM_KERNEL_CLASS();

    __aicore__ inline void Init(__gm__ uint8_t *x, __gm__ uint8_t *y, __gm__ uint8_t *z,
                               uint32_t totalLength, uint32_t tileLength);
    __aicore__ inline void Process();

private:
    __aicore__ inline void CopyIn(uint32_t index);
    __aicore__ inline void Compute(uint32_t index);
    __aicore__ inline void CopyOut(uint32_t index);

    TPipe pipe;
    TQue<QUE_POSITION::VECIN, ADD_CUSTOM_BASE_DEPTH> inputQueueX;  // 输入 x 缓存队列
    TQue<QUE_POSITION::VECIN, ADD_CUSTOM_BASE_DEPTH> inputQueueY;  // 输入 y 缓存队列
    TQue<QUE_POSITION::VECOUT, ADD_CUSTOM_BASE_DEPTH> outputQueue; // 输出 z 缓存队列

    GlobalTensor<DT> xGm;
    GlobalTensor<DT> yGm;
    GlobalTensor<DT> zGm;

    uint32_t totalLength_; // 参与计算的元素总数（N2 * N1）
    uint32_t tileLength_;  // 单 tile 元素数
    uint32_t tileNum_;     // tile 数量（向上取整）
};

} // namespace AddCustom

#endif // ADD_CUSTOM_KERNEL_H