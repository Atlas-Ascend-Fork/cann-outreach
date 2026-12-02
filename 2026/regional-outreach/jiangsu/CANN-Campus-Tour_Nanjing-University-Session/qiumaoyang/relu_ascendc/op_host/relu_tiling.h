/**
 * @file relu_tiling.h
 * @brief Relu 算子 Tiling 数据结构与 Host 侧 Tiling 计算接口。
 *
 * 本头文件同时被 Host 侧与 Kernel 侧引用：
 *   - Host 侧（op_host/relu_host.cpp）调用 ComputeReluTiling() 计算多核切分参数，
 *     并通过 GM tiling buffer 把 ReluTilingData 下发给 Kernel；
 *   - Kernel 侧（op_kernel/relu_kernel.cpp）只使用 ReluTilingData 结构体读取参数，
 *     不参与 Tiling 计算。
 *
 * 设计约束（float16，ND，4 维 shape [N4, N3, N2, N1]）：
 *   - GM <-> UB 的搬运按 32B 对齐：float16 下 32B 对应 16 个元素；
 *   - 除最后一个核外，每个核负责的元素个数均为 32B 对齐；
 *   - 最后一个核的尾块可能不满足对齐要求，Kernel 侧使用 DataCopyPad 处理。
 */
#ifndef RELU_TILING_H
#define RELU_TILING_H

#include <stdint.h>

namespace relu {
// float16 单元素字节数
constexpr uint32_t kElementSize = 2U;
// 32B 对齐粒度对应的元素个数（32B / 2B = 16）
constexpr uint32_t kAlignElements = 16U;
// 单核单次搬运的元素上限：8192 * 2B = 16KB，双缓冲下 4 个 buffer 共 64KB，
// 可满足 Ascend 910B/310B 的 Unified Buffer（UB）容量约束。
constexpr uint32_t kMaxTileElements = 8192U;
// 每个核内部期望切分的 tile 个数，用于在并行度与搬运效率之间取得平衡
constexpr uint32_t kTileNumPerCore = 8U;
// 默认使用核数、允许的最大核数
// 说明：kMaxBlockNum 为 Host 侧校验上限，实际可下发核数不能超过设备 AIV 核数
//      （Ascend 910B / 310B 系列通常不超过 24），建议保持默认值 0 由 Tiling 自动选择。
constexpr uint32_t kDefaultBlockNum = 8U;
constexpr uint32_t kMaxBlockNum = 24U;
// 元素总数上限（保证 uint32_t 类型的 tiling 字段与搬运长度不溢出）
constexpr uint64_t kMaxTotalLength = 4294967295ULL;

/**
 * @brief Relu 算子 Tiling 参数。
 *
 * 该结构体由 Host 侧计算后按字节拷贝到 GM tiling buffer，
 * Kernel 侧通过 GM 指针直接读取（POD 结构，无指针成员，可安全跨设备传递）。
 */
struct ReluTilingData {
    uint64_t totalLength;      // 输入 / 输出元素总数
    uint32_t blockNum;         // 实际参与计算的 AI Core 个数
    uint32_t numPerCore;       // 每个核负责的元素个数（32B 对齐，最后一个核除外）
    uint32_t tileLength;       // 单次搬运 / 计算的元素个数（32B 对齐）
    uint32_t tailNumLastCore;  // 最后一个核实际负责的元素个数
};

/**
 * @brief 根据 4 维 shape 与期望核数计算 Tiling 参数。
 *
 * @param shape    4 维形状 [N4, N3, N2, N1]，各维必须大于 0
 * @param blockNum 期望使用的 AI Core 个数，传 0 表示使用默认值 kDefaultBlockNum
 * @param tiling   输出参数，计算成功时被完整填充
 * @return 计算成功返回 true；shape 非法（存在 0 维、元素总数越界）返回 false
 */
bool ComputeReluTiling(const uint64_t shape[4], uint32_t blockNum, ReluTilingData &tiling);

}  // namespace relu

#endif  // RELU_TILING_H
