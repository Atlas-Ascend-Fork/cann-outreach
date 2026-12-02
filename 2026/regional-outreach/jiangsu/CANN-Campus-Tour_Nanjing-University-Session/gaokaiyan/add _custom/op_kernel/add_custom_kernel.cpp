/**
 * @file    add_custom_kernel.cpp
 * @brief   add_custom 算子 Kernel 侧实现（Ascend C）。
 *
 * 功能：对两个 float16 张量 x、y 做逐元素加法，z = x + y。
 *       数据格式 ND，Shape 2D [N2, N1]。
 *
 * 实现：双缓冲 + 向量管线（GM <-> UB），按 Host 端 Tiling 给出的块划分分块处理，
 *       用 CopyIn / 向量计算 Add / CopyOut 完成 GM->UB 读取、计算、UB->GM 写回。
 *
 * 入参：
 *   x, y, z : GM 地址（float16 张量）
 *   tiling  : 指向 AddCustomTiling 的 GM 地址
 */
#include "kernel_operator.h"

#include "add_custom_tiling.h"  // AddCustomTiling（与 Host 端共享同一头文件）

using namespace AscendC;
using optiling::add_custom::AddCustomTiling;

extern "C" __aicore__ void add_custom(GM_ADDR x, GM_ADDR y, GM_ADDR z, GM_ADDR tiling)
{
    // 1. 解析 tiling（由 Host 端 AddCustomImpl::Tiling 填充）
    auto *tilingParam = static_cast<AddCustomTiling *>(tiling);
    const uint32_t blockNum = tilingParam->blockNum;      // 块总数
    const uint32_t blockDim = tilingParam->blockDim;      // 满块元素数
    const uint32_t tailDim  = tilingParam->tailBlockDim;  // 尾块元素数（可能 <= blockDim）

    // 2. 申请 UB（双缓冲），每块 blockDim 个 float16
    constexpr int32_t BUFFER_NUM = 2;
    Tensor<float16_t> xLocal(BUFFER_NUM, blockDim);
    Tensor<float16_t> yLocal(BUFFER_NUM, blockDim);
    Tensor<float16_t> zLocal(BUFFER_NUM, blockDim);

    TPipe pipe;

    // 3. 分块处理
    for (uint32_t blockIdx = 0; blockIdx < blockNum; ++blockIdx) {
        // 当前块元素数：除最后一块外都是满块 blockDim，最后一块为 tailDim
        const uint32_t curDim = (blockIdx == blockNum - 1) ? tailDim : blockDim;
        // 当前块在 GM 中的字节偏移（float16 每个元素 2 字节）
        const uint32_t curOffsetBytes = blockIdx * blockDim * static_cast<uint32_t>(sizeof(float16_t));

        // 3.1 GM -> UB：读取 x、y（异步 DMA，双缓冲由 TPipe 自动管理）
        pipe.CopyIn(xLocal, x + curOffsetBytes, curDim);
        pipe.CopyIn(yLocal, y + curOffsetBytes, curDim);

        // 3.2 向量计算：z = x + y（float16 原生支持）
        Add(zLocal, xLocal, yLocal, curDim);

        // 3.3 UB -> GM：写回结果 z
        pipe.CopyOut(z + curOffsetBytes, zLocal, curDim);
    }
}
