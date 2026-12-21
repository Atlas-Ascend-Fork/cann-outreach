/**
 * @file add_custom_kernel.cpp
 * @brief add_custom 算子 Kernel 侧实现（Ascend C）。
 *
 * 算子功能：z = x + y（逐元素加法）
 *   - 输入 x: [N2, N1] float16 ND
 *   - 输入 y: [N2, N1] float16 ND
 *   - 输出 z: [N2, N1] float16 ND
 *
 * 执行流程（每核）：
 *   1. 根据 blockIdx 计算本核处理的数据偏移；
 *   2. 循环处理每个 block（blockFactor 个元素）；
 *   3. 每次循环：
 *      a. 从 GM（Global Memory）搬运 x、y 数据到 UB（Unified Buffer）；
 *      b. 在 UB 中执行逐元素加法（x + y -> z）；
 *      c. 将结果从 UB 搬运回 GM。
 *
 * 编译方式：
 *   bisheng --npu-arch=dav-v220 -O2 -std=c++17 \
 *       -c add_custom_kernel.cpp -o add_custom_kernel.o \
 *       -I op_host -I op_kernel -I ${ASCEND_TOOLKIT_HOME}/include
 */

#include "add_custom_kernel.h"

namespace AddCustom {

    /**
     * @brief Kernel 入口函数（NPU AI Core 执行）。
     *
     * 说明：
     *   - 此函数由框架调度，每个 AI Core 独立执行一次。
     *   - 参数通过 GM（Global Memory）传递：
     *       xGm:  输入 x 的 GM 地址
     *       yGm:  输入 y 的 GM 地址
     *       zGm:  输出 z 的 GM 地址
     *       tiling: tiling 参数（由 Host 侧计算并传入）
     *
     * @param xGm   输入 x 的 GM 地址。
     * @param yGm   输入 y 的 GM 地址。
     * @param zGm   输出 z 的 GM 地址。
     * @param tilingAddr tiling 参数的 GM 地址。
     */
    __aicore__ inline void addCustomKernel(__gm__ half *xGm, __gm__ half *yGm, __gm__ half *zGm,
                                           __gm__ uint8_t *tilingAddr)
    {
        // 1. 解析 tiling 参数（从 GM 读取）
        AddCustomTiling::TilingData tiling;
        // 说明：tiling 参数按序列化格式存储（见 add_custom_tiling.cpp 的 serializeTiling）
        // 此处假设 tilingAddr 指向已解析的 TilingData 结构体（实际工程中需反序列化）。
        // 为简化示例，假设 Host 侧已将 TilingData 直接写入 GM（未按序列化格式）。
        // 实际实现中应调用反序列化函数或按序列化布局逐字段读取。
        tiling = *reinterpret_cast<AddCustomTiling::TilingData *>(tilingAddr);

        // 2. 初始化 Kernel 类
        KernelAddCustom kernel;
        kernel.Init(xGm, yGm, zGm, tiling);

        // 3. 执行核函数
        kernel.Process();
    }

} // namespace AddCustom

/**
 * @brief 全局入口函数（供框架调度）。
 *
 * 说明：
 *   - 框架通过此函数调度 Kernel 执行。
 *   - 参数顺序：xGm, yGm, zGm, tilingAddr。
 *   - 每个 AI Core 独立调用一次，blockIdx 由硬件提供。
 */
__global__ __aicore__ void add_custom_kernel_entry(__gm__ half *xGm, __gm__ half *yGm,
                                                     __gm__ half *zGm, __gm__ uint8_t *tilingAddr)
{
    AddCustom::addCustomKernel(xGm, yGm, zGm, tilingAddr);
}

/**
 * @brief 简化的核函数实现（单核版本，便于理解与调试）。
 *
 * 说明：
 *   - 此函数不使用多核并行，仅由单个 core 顺序处理全部数据。
 *   - 适用于小数据量或调试场景。
 *   - 实际工程中应使用多核版本（addCustomKernel）以提升性能。
 *
 * @param xGm   输入 x 的 GM 地址。
 * @param yGm   输入 y 的 GM 地址。
 * @param zGm   输出 z 的 GM 地址。
 * @param totalLength 元素总数。
 */
__aicore__ inline void addCustomKernelSingleCore(__gm__ half *xGm, __gm__ half *yGm,
                                                 __gm__ half *zGm, uint64_t totalLength)
{
    // 简化实现：单次循环处理全部数据（假设数据量较小，UB 可容纳）
    // 实际工程中应根据 UB 容量分块处理。

    // 1. 分配 UB 空间
    LocalTensor<half> xLocal = AllocTensor<half>(totalLength * sizeof(half));
    LocalTensor<half> yLocal = AllocTensor<half>(totalLength * sizeof(half));
    LocalTensor<half> zLocal = AllocTensor<half>(totalLength * sizeof(half));

    // 2. 从 GM 搬运到 UB
    DataCopy(xLocal, xGm, totalLength);
    DataCopy(yLocal, yGm, totalLength);

    // 3. 执行逐元素加法
    Add(zLocal, xLocal, yLocal, totalLength);

    // 4. 搬运结果到 GM
    DataCopy(zGm, zLocal, totalLength);

    // 5. 释放 UB 空间
    FreeTensor(xLocal);
    FreeTensor(yLocal);
    FreeTensor(zLocal);
}

/**
 * @brief 全局入口函数（单核版本，供调试使用）。
 *
 * 说明：
 *   - 仅由单个 core 执行，适用于小数据量或调试。
 *   - 参数顺序：xGm, yGm, zGm, totalLength。
 */
__global__ __aicore__ void add_custom_kernel_single_core(__gm__ half *xGm, __gm__ half *yGm,
                                                         __gm__ half *zGm, uint64_t totalLength)
{
    AddCustom::addCustomKernelSingleCore(xGm, yGm, zGm, totalLength);
}
