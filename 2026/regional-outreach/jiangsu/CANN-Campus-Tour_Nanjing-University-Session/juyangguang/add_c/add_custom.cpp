/**
 * @file    add_custom.cpp
 * @brief   Ascend C 自定义算子 add_custom：对两个输入张量 x, y 执行逐元素加法
 *
 * 算子名称   : add_custom
 * 数学公式   : z = x + y
 * 输入       : x (float16, 2D [N2, N1], ND 格式)
 *              y (float16, 2D [N2, N1], ND 格式)
 * 输出       : z (float16, 2D [N2, N1], ND 格式)
 * 数据类型   : float16 (__half)
 * 数据格式   : ND（最后一维连续，逐元素运算与布局无关，按总元素数处理）
 */

#include "kernel_operator.h"

namespace {

constexpr int64_t BLOCK_SIZE = 1024;  // 每块处理的元素数（float16，2KB/块）

}  // namespace

/**
 * @brief 逐元素加法核函数（运行于 AI Core 向量单元）
 *
 * @param x     输入张量 x 的 GM（HBM）地址
 * @param y     输入张量 y 的 GM（HBM）地址
 * @param z     输出张量 z 的 GM（HBM）地址
 * @param size  张量总元素数 = N2 * N1
 */
extern "C" __global__ __aicore__ void add_custom(GM_ADDR x, GM_ADDR y, GM_ADDR z, int64_t size)
{
    TPipe pipe;

    // ---------------- 数据队列（GM <-> UB 搬运） ----------------
    // x / y 共用 QUE0 输入队列，z 使用 QUE1 输出队列
    TQue<QuePosition::QUE0, QueMode::BLOCKING, 1> xQ;
    TQue<QuePosition::QUE0, QueMode::BLOCKING, 1> yQ;
    TQue<QuePosition::QUE1, QueMode::BLOCKING, 1> zQ;

    pipe.InitQue(xQ, x);
    pipe.InitQue(yQ, y);
    pipe.InitQue(zQ, z);

    // ---------------- UB（统一缓冲区）存储 ----------------
    TBuf<CalMode::VECTOR, 1> xBuf;
    TBuf<CalMode::VECTOR, 1> yBuf;
    TBuf<CalMode::VECTOR, 1> zBuf;

    pipe.InitBuf(xBuf);
    pipe.InitBuf(yBuf);
    pipe.InitBuf(zBuf);

    // ---------------- 分块计算循环 ----------------
    int64_t blockCount = (size + BLOCK_SIZE - 1) / BLOCK_SIZE;

    for (int64_t i = 0; i < blockCount; ++i) {
        // 最后一块可能不满 BLOCK_SIZE，单独计算
        int64_t curSize = (i == blockCount - 1)
                              ? (size - (blockCount - 1) * BLOCK_SIZE)
                              : BLOCK_SIZE;

        // 1. GM -> UB：加载本块的 x、y
        xQ.GetBlock(xBuf, curSize);
        yQ.GetBlock(yBuf, curSize);

        // 2. 向量逐元素加法：z = x + y
        AscendC::Add(zBuf, xBuf, yBuf, curSize);

        // 3. UB -> GM：写回本块结果
        zQ.SetBlock(zBuf, curSize);
    }
}
