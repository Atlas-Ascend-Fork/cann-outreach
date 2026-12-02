/**
 * @file    add_custom.cpp
 * @brief   add_custom 算子 Kernel 侧实现
 *
 * 算子定义: z = x + y (逐元素加法)
 *   x, y, z: 2 维 float16 张量, ND 格式, shape [N2, N1]
 *
 * 实现方式: 一维展平后按块划分, 每个 AI Core 以"隔块轮转"方式
 * 处理若干块, 单块数据流为 GM -> L1 -> UB (向量加法) -> L1 -> GM。
 */
#include "kernel_operator.h"
#include "add_custom_tiling.h"

using namespace AscendC;

extern "C" __aicore__ void add_custom(__gm__ half *x, __gm__ half *y, __gm__ half *z,
                                      __gm__ TilingAddCustom *tiling)
{
    TPipe pipe;

    const uint32_t blockDim = tiling->blockDim;       // 单块元素数
    const uint32_t totalElem = tiling->totalElem;     // 总元素数 (N2 * N1)
    const uint32_t coreNum = tiling->coreNum;         // 参与的 AI Core 总数
    const uint32_t blockNumPerCore = tiling->blockNumPerCore;

    // L1 缓冲区: 每个张量一块 (blockDim * sizeof(half) = 16KB)
    TQue<QuePosition::L1, TPosition::DEV> l1XBuf, l1YBuf, l1ZBuf;
    InitQue(l1XBuf, 1, blockDim * sizeof(half), &pipe);
    InitQue(l1YBuf, 1, blockDim * sizeof(half), &pipe);
    InitQue(l1ZBuf, 1, blockDim * sizeof(half), &pipe);

    // UB 缓冲区: 每个张量一块
    TQue<QuePosition::UB> ubXBuf, ubYBuf, ubZBuf;
    InitQue(ubXBuf, 1, blockDim * sizeof(half), &pipe);
    InitQue(ubYBuf, 1, blockDim * sizeof(half), &pipe);
    InitQue(ubZBuf, 1, blockDim * sizeof(half), &pipe);

    const uint32_t coreId = GetAscendCId();

    for (uint32_t blockIdx = 0; blockIdx < blockNumPerCore; ++blockIdx) {
        const uint32_t globalBlock = coreId + blockIdx * coreNum;
        const uint32_t startElem = globalBlock * blockDim;
        // 块数少于 coreNum * blockNumPerCore 时, 多出的轮次直接退出
        if (startElem >= totalElem) {
            break;
        }
        const uint32_t tailElem = totalElem - startElem;
        const uint32_t curElem = (tailElem >= blockDim) ? blockDim : tailElem;

        // GM -> L1
        DataCopy(l1XBuf, x + startElem, curElem);
        DataCopy(l1YBuf, y + startElem, curElem);
        l1XBuf.EnQue();
        l1YBuf.EnQue();

        // L1 -> UB
        ubXBuf.Alloc();
        ubYBuf.Alloc();
        ubZBuf.Alloc();
        DataCopy(ubXBuf, l1XBuf, curElem);
        DataCopy(ubYBuf, l1YBuf, curElem);
        l1XBuf.DeQue();
        l1YBuf.DeQue();
        ubXBuf.EnQue();
        ubYBuf.EnQue();

        // UB 向量计算: z = x + y
        Add(ubZBuf, ubXBuf, ubYBuf, curElem);
        ubXBuf.DeQue();
        ubYBuf.DeQue();
        ubZBuf.EnQue();

        // UB -> L1
        DataCopy(l1ZBuf, ubZBuf, curElem);
        ubZBuf.DeQue();
        l1ZBuf.EnQue();

        // L1 -> GM
        DataCopy(z + startElem, l1ZBuf, curElem);
        l1ZBuf.DeQue();
        l1ZBuf.Free();
        ubXBuf.Free();
        ubYBuf.Free();
        ubZBuf.Free();
    }
}
