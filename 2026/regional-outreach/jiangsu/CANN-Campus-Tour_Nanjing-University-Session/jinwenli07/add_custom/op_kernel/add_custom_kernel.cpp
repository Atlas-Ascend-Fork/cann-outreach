/**
 * @file    add_custom_kernel.cpp
 * @brief   add_custom 算子 Kernel 侧实现（Ascend C）
 *
 * 功能：在昇腾 AI 核心（AI Core）上实现逐元素加法 z = x + y。
 *   - 数据类型：float16（__half）
 *   - 数据格式：ND（内存连续，2 维张量展平为一维处理）
 *   - 数据流：GM --CopyIn--> UB --AddIn(向量单元)--> UB --CopyOut--> GM
 *
 * 处理策略：
 *   按固定块大小 BLOCK_LEN（16 个 float16 = 32 字节）分块搬运与计算。
 *   前 blockNum-1 块均为满块（BLOCK_LEN），末块长度为 tiling.tailLen。
 *
 * 约定（与官方 Ascend C 样例一致）：
 *   - 内部实现函数使用 __aicore__ inline
 *   - 算子入口函数使用 extern "C" __global__，且函数名与算子名一致
 */
#include "kernel_operator.h"

#include "add_custom_tiling.h"

using namespace AscendC;

using optiling::AddCustomTiling;
using optiling::BLOCK_LEN;
using optiling::BLOCK_SIZE;

namespace {

/**
 * @brief Kernel 主体：分块执行 z = x + y
 *
 * @param xGM    输入张量 x 的 GM 张量（float16）
 * @param yGM    输入张量 y 的 GM 张量（float16）
 * @param zGM    输出张量 z 的 GM 张量（float16）
 * @param tiling tiling 信息（块数 / 块长 / 末块长）
 */
__aicore__ inline AddCustomKernelImpl(GlobalTensor<__half> &xGM,
                                      GlobalTensor<__half> &yGM,
                                      GlobalTensor<__half> &zGM,
                                      const AddCustomTiling &tiling)
{
    // ------------------------------------------------------------------
    // 1. 初始化 pipe 与 UB（Unified Buffer）
    //    每块 32 字节（BLOCK_SIZE），对应 16 个 float16（BLOCK_LEN）
    // ------------------------------------------------------------------
    TPipe pipe;
    TBuf<__half> xBuf, yBuf, zBuf;
    xBuf.InitBuffer<PIPE_B>(BLOCK_SIZE);
    yBuf.InitBuffer<PIPE_B>(BLOCK_SIZE);
    zBuf.InitBuffer<PIPE_B>(BLOCK_SIZE);

    __half *xUB = xBuf.GetTensor<__half>();
    __half *yUB = yBuf.GetTensor<__half>();
    __half *zUB = zBuf.GetTensor<__half>();

    // ------------------------------------------------------------------
    // 2. 分块循环：GM -> UB -> 向量加 -> UB -> GM
    // ------------------------------------------------------------------
    const uint32_t blockNum = tiling.blockNum;
    const uint32_t tailLen = tiling.tailLen;

    for (uint32_t blockIdx = 0; blockIdx < blockNum; ++blockIdx) {
        // 末块可能不满 BLOCK_LEN，需单独处理长度
        const uint32_t curLen = (blockIdx == blockNum - 1) ? tailLen : BLOCK_LEN;
        const uint32_t gmOffset = blockIdx * BLOCK_LEN;

        // GM -> UB（2D 模式，offset/length 以元素为单位）
        CopyIn<CopyMode::COPY_IN_2D, BoundaryCmd::NONE>(
            pipe, xBuf, xGM, gmOffset, curLen);
        CopyIn<CopyMode::COPY_IN_2D, BoundaryCmd::NONE>(
            pipe, yBuf, yGM, gmOffset, curLen);

        // 向量单元：逐元素加法 z = x + y（dst = src1 + src2）
        AddIn<__half>(pipe, zUB, xUB, yUB, curLen);

        // UB -> GM
        CopyOut<CopyMode::COPY_OUT_2D, BoundaryCmd::NONE>(
            pipe, zBuf, zGM, gmOffset, curLen);
    }
}

}  // namespace

/**
 * @brief 算子 Kernel 入口（函数名与算子名一致，供 CANN 框架调用）
 *
 * @param x         输入张量 x（GM 地址，float16）
 * @param y         输入张量 y（GM 地址，float16）
 * @param z         输出张量 z（GM 地址，float16）
 * @param tilingPtr tiling 数据指针（Host 侧填充的 AddCustomTiling）
 */
extern "C" __global__ void add_custom(const __gm__ __half *x,
                                      const __gm__ __half *y,
                                      __gm__ __half *z,
                                      const void *tilingPtr)
{
    const AddCustomTiling *tiling = static_cast<const AddCustomTiling *>(tilingPtr);

    // 将裸 GM 地址封装为 GlobalTensor 视图
    GlobalTensor<__half> xGM, yGM, zGM;
    xGM.SetGlobalBuffer(x);
    yGM.SetGlobalBuffer(y);
    zGM.SetGlobalBuffer(z);

    AddCustomKernelImpl(xGM, yGM, zGM, *tiling);
}
