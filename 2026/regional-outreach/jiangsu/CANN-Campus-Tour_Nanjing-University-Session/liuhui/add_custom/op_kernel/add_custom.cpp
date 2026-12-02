/**
 * @file    add_custom.cpp
 * @brief   Ascend C 自定义算子 add_custom：逐元素加法 z = x + y
 *
 * 算子规格：
 *   - 名称       : add_custom
 *   - 功能       : 对两个输入张量 x, y 执行逐元素加法，输出 z
 *   - 数学公式   : z[i] = x[i] + y[i]
 *   - 张量维度   : 2 维 [N2, N1]
 *   - 数据类型   : float16 (THalf)
 *   - 数据格式   : ND
 *
 * 并行策略：
 *   - 多 AICore 数据分片（按 core 均分总元素数）
 *   - 每个 AICore 内使用双缓冲流水线（CopyIn / 计算 / CopyOut 三级重叠）
 */

#include "kernel_operator.h"

using namespace AscendC;

// ========================== 可调参数 ==========================
constexpr int32_t BLOCK_SIZE   = 8192;   // 每个 AICore 单次 DMA 搬运的元素数
constexpr int32_t PIPE_STAGES  = 2;      // 流水线级数（双缓冲）

// ========================== 工具函数 ==========================
static __aicore__ inline int64_t Min64(int64_t a, int64_t b)
{
    return a < b ? a : b;
}

// ========================== 算子入口 ==========================
/**
 * @brief  add_custom 算子主函数
 *
 * @param x       输入张量 x 的 GM 地址
 * @param y       输入张量 y 的 GM 地址
 * @param z       输出张量 z 的 GM 地址
 * @param size    参与计算的总元素个数（= N2 * N1）
 */
__aicore__ inline void AddCustom(
    GM_ADDR x,
    GM_ADDR y,
    GM_ADDR z,
    const int64_t &size)
{
    if (size <= 0) {
        return;
    }

    // ---------- 1. 多 AICore 数据分片 ----------
    int32_t coreIdx = GetCoreId();
    int32_t coreNum = GetCoreNum();

    // 向上取整均分，余数分给前面的 core
    int64_t perCoreBase = size / coreNum;
    int64_t remainder   = size % coreNum;

    int64_t curCoreSize = perCoreBase + (coreIdx < remainder ? 1 : 0);
    int64_t curCoreStart =
        (coreIdx < remainder)
            ? coreIdx * (perCoreBase + 1)
            : remainder * (perCoreBase + 1) + (coreIdx - remainder) * perCoreBase;

    if (curCoreSize <= 0) {
        return;
    }

    // ---------- 2. 分配 L1 双缓冲 ----------
    // x / y 共享 VECIN 空间（同一时刻只需一份输入缓冲）
    // 为简化，给 x, y, z 各分配独立缓冲
    constexpr int32_t BUF_ELEMS = BLOCK_SIZE * PIPE_STAGES;

    LocalTensor<THalf> xL1 = GetTBuf<BUF_ELEMS, THalf>(LocalTensorType::VECIN);
    LocalTensor<THalf> yL1 = GetTBuf<BUF_ELEMS, THalf>(LocalTensorType::VECIN);
    LocalTensor<THalf> zL1 = GetTBuf<BUF_ELEMS, THalf>(LocalTensorType::VECOUT);

    // ---------- 3. 流水线主循环 ----------
    // 将 curCoreSize 个元素拆成若干 BLOCK_SIZE 的块
    int64_t totalBlocks = (curCoreSize + BLOCK_SIZE - 1) / BLOCK_SIZE;

    // 预取第一块（stage 0）
    int64_t stage0Len = Min64(BLOCK_SIZE, curCoreSize);
    int64_t gmOff0    = curCoreStart * sizeof(THalf);
    CopyIn(xL1, x + gmOff0, stage0Len);
    CopyIn(yL1, y + gmOff0, stage0Len);
    SetFlag<QueInd::QUE_DMA>(FlagCmd::FINISH);   // 标记 DMA 完成
    WaitFlag<QueInd::QUE_DMA>(FlagCmd::FINISH);

    for (int64_t blockIdx = 0; blockIdx < totalBlocks; blockIdx++) {
        int32_t bufIdx = static_cast<int32_t>(blockIdx % PIPE_STAGES);
        int64_t bufOff = static_cast<int64_t>(bufIdx * BLOCK_SIZE);   // L1 内偏移（元素）
        int64_t elemOff = static_cast<int64_t>(blockIdx * BLOCK_SIZE); // 本 core 内元素偏移
        int64_t curLen  = Min64(BLOCK_SIZE, curCoreSize - elemOff);
        int64_t gmByteOff = (curCoreStart + elemOff) * sizeof(THalf);

        // --- 预取下一块（异步 DMA）---
        int64_t nextBlock = blockIdx + 1;
        if (nextBlock < totalBlocks) {
            int32_t nextBufIdx = static_cast<int32_t>(nextBlock % PIPE_STAGES);
            int64_t nextBufOff = static_cast<int64_t>(nextBufIdx * BLOCK_SIZE);
            int64_t nextElemOff = static_cast<int64_t>(nextBlock * BLOCK_SIZE);
            int64_t nextLen     = Min64(BLOCK_SIZE, curCoreSize - nextElemOff);
            int64_t nextGmOff   = (curCoreStart + nextElemOff) * sizeof(THalf);

            // 等当前 DMA 完成后再发下一次 DMA（同一条 DMA 队列）
            WaitFlag<QueInd::QUE_DMA>(FlagCmd::FINISH);
            CopyIn(xL1 + nextBufOff, x + nextGmOff, nextLen);
            CopyIn(yL1 + nextBufOff, y + nextGmOff, nextLen);
            SetFlag<QueInd::QUE_DMA>(FlagCmd::FINISH);
        }

        // --- 计算：z = x + y（向量引擎）---
        Add(zL1 + bufOff, xL1 + bufOff, yL1 + bufOff, curLen);

        // --- 写回 GM ---
        CopyOut(z + gmByteOff, zL1 + bufOff, curLen);
    }
}
