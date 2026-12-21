/**
 * @file add_custom_kernel_impl.cpp
 * @brief add_custom 算子 Kernel 侧核心计算逻辑的详细实现
 *
 * 本文件展示完整的 Ascend C 数据流：GM → UB → 计算 → UB → GM。
 * 使用标准的 Ascend C API，包括 TBuf 本地缓冲区和 AscendC::Add 向量加法。
 */
#include "kernel_operator.h"
#include "lib/c_util.h"

namespace opkernel {

/**
 * @brief 完整的数据流实现示例
 *
 * 展示如何使用 Ascend C 标准 API 实现逐元素加法：
 * 1. 使用 TQue 和 TBuf 管理 UB 内存
 * 2. 使用 DataCopy 在 GM 和 UB 之间传输数据
 * 3. 使用 AscendC::Add 执行向量加法
 * 4. 处理尾部数据（非整块情况）
 *
 * @param pipe  TPipe 实例，用于管理 UB 内存
 * @param xGm   输入 x 的 GM 地址
 * @param yGm   输入 y 的 GM 地址
 * @param zGm   输出 z 的 GM 地址
 * @param totalElements 总元素数
 * @param blockSize 每块处理的元素数
 */
__aicore__ inline void AddCustomFullImpl(AscendC::TPipe &pipe,
                                         GM_ADDR xGm, GM_ADDR yGm,
                                         GM_ADDR zGm, uint64_t totalElements,
                                         uint32_t blockSize)
{
    // 计算块数
    uint32_t blockNum = static_cast<uint32_t>((totalElements + blockSize - 1) /
                                               blockSize);

    // 为 UB 分配缓冲区
    // TBuf<AscendC::TPosition::VECCALC> 用于向量计算
    AscendC::TBuf<AscendC::TPosition::VECCALC> localX(
        pipe, sizeof(half) * blockSize);
    AscendC::TBuf<AscendC::TPosition::VECCALC> localY(
        pipe, sizeof(half) * blockSize);
    AscendC::TBuf<AscendC::TPosition::VECCALC> localZ(
        pipe, sizeof(half) * blockSize);

    // 按块循环处理
    for (uint32_t blockIdx = 0; blockIdx < blockNum; ++blockIdx) {
        uint64_t offset = static_cast<uint64_t>(blockIdx) * blockSize;

        // 计算当前块的实际元素数（处理尾部）
        uint32_t currentSize =
            (offset + blockSize > totalElements)
                ? static_cast<uint32_t>(totalElements - offset)
                : blockSize;

        // 步骤 1：从 GM 加载数据到 UB
        // DataCopy(dst, src, size)：src 为 GM 地址，dst 为 UB 本地指针
        AscendC::DataCopy(localX.GetPtr(), xGm + offset * sizeof(half),
                          currentSize * sizeof(half));
        AscendC::DataCopy(localY.GetPtr(), yGm + offset * sizeof(half),
                          currentSize * sizeof(half));

        // 等待数据加载完成
        pipe.Barrier();

        // 步骤 2：执行向量加法
        // AscendC::Add(dst, src0, src1, calcLength, isAligned)
        // - dst: 目标缓冲区本地指针
        // - src0, src1: 源缓冲区本地指针
        // - calcLength: 计算元素数
        // - isAligned: 是否对齐（false 表示非对齐访问）
        AscendC::Add(localZ.GetPtr(), localX.GetPtr(), localY.GetPtr(),
                     currentSize, false);

        // 等待计算完成
        pipe.Barrier();

        // 步骤 3：将结果从 UB 写回 GM
        // DataCopy(dst, src, size)：dst 为 GM 地址，src 为 UB 本地指针
        AscendC::DataCopy(zGm + offset * sizeof(half),
                          localZ.GetPtr(), currentSize * sizeof(half));

        // 等待写回完成（可选，根据性能需求决定）
        // pipe.Barrier();
    }
}

}  // namespace opkernel

/**
 * @brief 备用的 Kernel 入口实现（展示完整数据流）
 *
 * 如果需要使用更直接的实现方式，可以取消注释以下代码
 * 替换 add_custom.cpp 中的 extern "C" 入口函数。
 */
/*
extern "C" __global__ __aicore__ void add_custom_impl(
    GM_ADDR xGm, GM_ADDR yGm, GM_ADDR zGm, GM_ADDR tiling)
{
    GET_TILING_DATA(tilingData, tiling);

    uint64_t totalElements = static_cast<uint64_t>(tilingData.totalRow) *
                            tilingData.totalCol;
    uint32_t blockSize = 16384;  // 每块 16384 个元素（32KB）

    AscendC::TPipe pipe;
    opkernel::AddCustomFullImpl(pipe, xGm, yGm, zGm, totalElements, blockSize);
}
*/