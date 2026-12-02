/**
 * @file  add_custom_tiling.h
 * @brief add_custom 算子 Tiling 数据结构与 Tiling 计算接口声明。
 *
 * 该头文件同时被 Host 侧（op_host/）与 Kernel 侧（op_kernel/）包含：
 *   - Host 侧：调用 ComputeAddCustomTiling() 计算 tiling，并随核函数入参下发给 Device；
 *   - Kernel 侧：在核函数签名中按值接收该结构体，用于确定每核处理范围与单次搬运长度。
 *
 * 设计说明：
 *   1. 本工程为 Kernel 直调（KernelLaunch）模式，不经过 GE / Tiling 注册框架，
 *      因此采用纯 POD 结构体而非 BEGIN_TILING_DATA_DEF 宏——POD 的二进制布局在
 *      Host 与 Device 两侧严格一致，可被 aclrtLaunchKernel 按值安全 marshalling。
 *   2. 结构体与接口置于全局命名空间，与 Ascend C 生成代码（aclrtlaunch_add_custom.h）
 *      的引用方式保持一致，避免链接期符号不匹配。
 */

#ifndef ADD_CUSTOM_TILING_H
#define ADD_CUSTOM_TILING_H

// 使用 C 风格 <stdint.h> 而非 <cstdint>：该头文件同时被 Device 侧 Kernel 包含，
// <stdint.h> 保证 uint32_t 等类型位于全局命名空间，兼容 Ascend C 编译器的 freestanding 环境。
#include <stdint.h>

/** @brief 搬运/计算粒度的对齐元素数（half 下 16 * 2B = 32B，等于一个 DataBlock）。 */
constexpr uint32_t ADD_CUSTOM_ALIGN_ELEM_NUM = 16;

/** @brief 数据类型 float16 的字节宽度（Host 侧不可见 Ascend C 的 half 类型，故用常量表达）。 */
constexpr uint32_t ADD_CUSTOM_DTYPE_BYTES = 2;

/** @brief 每个 AI Core 期望承担的最小元素数，用于决定实际启用的核数。 */
constexpr uint32_t ADD_CUSTOM_MIN_ELEM_PER_CORE = 2048;

/** @brief UB 队列个数：x、y 两路输入 + z 一路输出。 */
constexpr uint32_t ADD_CUSTOM_QUEUE_NUM = 3;

/** @brief 每个队列的缓冲深度：2 表示双缓冲。 */
constexpr uint32_t ADD_CUSTOM_BUFFER_NUM = 2;

/**
 * @brief 可用于 tile 缓冲的 UB 预算（Byte）。
 *
 * Ascend 910B / 310P 系列的单核 UB 为 192 KB。这里只使用 128 KB 作为 tile 预算，
 * 剩余 64 KB 留给 TPipe 的事件标志、编译器临时空间等，避免 InitBuffer 失败。
 */
constexpr uint32_t ADD_CUSTOM_UB_BUDGET_BYTES = 128U * 1024U;

/**
 * @brief 单个 Tile 的元素数上限（未对齐的推导值）。
 *
 * 推导：预算 / (队列数 × 缓冲深度 × 单元素字节) = 128KB / (3 × 2 × 2B) = 10922 元素，
 * 实际使用时会向下对齐到 16 元素 → 10912 元素（约 21.3 KB / 缓冲）。
 * tile 越大，单核内循环次数越少，EnQue / DeQue 同步开销越低。
 */
constexpr uint32_t ADD_CUSTOM_MAX_TILE_ELEM_NUM =
    (ADD_CUSTOM_UB_BUDGET_BYTES / (ADD_CUSTOM_QUEUE_NUM * ADD_CUSTOM_BUFFER_NUM * ADD_CUSTOM_DTYPE_BYTES)) /
    ADD_CUSTOM_ALIGN_ELEM_NUM * ADD_CUSTOM_ALIGN_ELEM_NUM;

/** @brief 保守的 AI Core 上限，用于 Host 侧在拿不到平台信息时兜底。 */
constexpr uint32_t ADD_CUSTOM_MAX_AI_CORE_NUM = 64;

/**
 * @brief add_custom 算子的 Tiling 参数。
 *
 * 6 个 uint32_t 字段，结构体总长 24 Byte，可安全地作为核函数入参按值传递。
 */
struct AddCustomTilingData {
    uint32_t totalLength;    ///< 元素总数，即 N2 * N1（已按对齐粒度向上取整）
    uint32_t blockLength;    ///< 单核处理的元素数（向上取整，最后一核可能更短）
    uint32_t tileLength;     ///< 单次搬运的元素数（已按对齐粒度对齐）
    uint32_t tileNum;        ///< 单核覆盖一个区间所需的 tile 数（信息字段）
    uint32_t coreNum;        ///< 启用（launch 的 blockDim）的 AI Core 数
    uint32_t alignElemNum;   ///< 对齐粒度，保留字段，便于后续切换到 64B 对齐
};

/**
 * @brief 把元素数向上对齐到对齐粒度。
 *
 * @param [in] len 元素数
 * @return 对齐后的元素数
 */
inline uint32_t AlignUpElem(uint32_t len)
{
    return (len + ADD_CUSTOM_ALIGN_ELEM_NUM - 1) / ADD_CUSTOM_ALIGN_ELEM_NUM * ADD_CUSTOM_ALIGN_ELEM_NUM;
}

/**
 * @brief 计算 add_custom 的 Tiling 参数。
 *
 * @param [in]  rawLength    元素总数（N2 * N1，未对齐）
 * @param [in]  coreNumHint  Host 侧期望使用的 AI Core 数；传 0 表示按默认策略推断
 * @param [out] tiling       输出 tiling，内部会把 totalLength 向上对齐
 * @return 实际启用的 AI Core 数（即 launch 时使用的 blockDim），参数非法时返回 0
 */
uint32_t ComputeAddCustomTiling(uint32_t rawLength, uint32_t coreNumHint, AddCustomTilingData* tiling);

#endif  // ADD_CUSTOM_TILING_H
