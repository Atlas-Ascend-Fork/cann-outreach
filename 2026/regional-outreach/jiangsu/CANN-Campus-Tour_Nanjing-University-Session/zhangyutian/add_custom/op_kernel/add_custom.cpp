/**
 * @file add_custom.cpp
 * @brief add_custom 算子设备核（Ascend C）
 *
 * 功能：z = x + y，逐元素加法
 * 输入/输出：2D 张量 [N2, N1]，float16 (half)，ND 格式
 *
 * 实现策略：
 *   1. 将 2D ND 张量视为连续一维元素序列（ND 格式内存连续）；
 *   2. 按 tiling 分块（blockSize 个元素/块）循环；
 *   3. 每块：DMA 搬运 x/y 的 GM->UB，向量单元 Add 计算，
 *      DMA 搬运结果 z 的 UB->GM；
 *   4. 最后一块按 lastBlockSize 处理不满块，保证边界安全。
 */
#include "kernel_operator.h"

#include "add_custom_tiling.h"

using namespace AscendC;

extern "C" __global__ __aicore__ void add_custom(GM_ADDR x, GM_ADDR y, GM_ADDR z, GM_ADDR tiling)
{
    // ---- 1. 读取 Tiling 数据 ----
    const AddCustomTilingData *tilingData = reinterpret_cast<const AddCustomTilingData *>(tiling);
    const int32_t blockCount = tilingData->blockCount;
    const int32_t blockSize = tilingData->blockSize;
    const int32_t lastBlockSize = tilingData->lastBlockSize;

    // ---- 2. 创建 Pipe 与 UB 队列（单缓冲即可保证正确性） ----
    TPipe pipe;
    TQue<QuePosition::VECIN, 1> xLocal(pipe, AllocAttr::UB, blockSize * sizeof(half));
    TQue<QuePosition::VECIN, 1> yLocal(pipe, AllocAttr::UB, blockSize * sizeof(half));
    TQue<QuePosition::VECOUT, 1> zLocal(pipe, AllocAttr::UB, blockSize * sizeof(half));

    // ---- 3. 按块循环：GM->UB -> Add -> UB->GM ----
    for (int32_t blockId = 0; blockId < blockCount; ++blockId) {
        const int32_t curSize = (blockId == blockCount - 1) ? lastBlockSize : blockSize;
        const int64_t offset = static_cast<int64_t>(blockId) * blockSize;
        const int64_t byteOffset = offset * sizeof(half);

        // 初始化本块使用的 UB 缓冲区
        pipe.InitBuffer(&xLocal, 1);
        pipe.InitBuffer(&yLocal, 1);

        // DMA：GM -> UB
        DataCopy(xLocal.Get(), x + byteOffset, curSize);
        DataCopy(yLocal.Get(), y + byteOffset, curSize);

        // 从队列中分配 LocalTensor（内部隐式等待 DMA 完成）
        LocalTensor<half> xIn = xLocal.AllocTensor<half>();
        LocalTensor<half> yIn = yLocal.AllocTensor<half>();
        LocalTensor<half> zOut = zLocal.AllocTensor<half>();

        // 向量单元：逐元素加法 z = x + y
        Add(zOut, xIn, yIn, curSize);

        // DMA：UB -> GM
        DataCopy(z + byteOffset, zOut, curSize);

        // 释放 Tensor（归还 UB 缓冲区）
        xLocal.FreeTensor(xIn);
        yLocal.FreeTensor(yIn);
        zLocal.FreeTensor(zOut);
    }
}
