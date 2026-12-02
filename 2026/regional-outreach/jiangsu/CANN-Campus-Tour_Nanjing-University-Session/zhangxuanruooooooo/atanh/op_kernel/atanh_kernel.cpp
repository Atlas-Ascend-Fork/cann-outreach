/**
 * @file atanh_kernel.cpp
 * @brief Atanh算子的AscendC kernel实现
 *
 * 数学公式:
 *   atanh(x) = 0.5 * ln((1+x)/(1-x)) = 0.5 * (ln(1+x) - ln(1-x))
 *
 * 数据流:
 *   GM(x) --DataCopy--> UB(xQueue)
 *     --Adds(+1) / Adds(-1) / ln / Sub / Muls--> UB(calcQueue)
 *     --DataCopy--> GM(y)
 */
#include "kernel_operator.h"

using namespace AscendC;

// 注意: 该结构体需与 op_host/atanh_tiling.cpp 中的定义保持一致(两侧独立编译)
struct TilingData : public AscendC::Tiling::Base {
    uint32_t totalElementNum{0};   // 输入总元素数
    uint32_t blockLength{0};       // 每个block的元素个数
    uint32_t lastBlockLength{0};   // 最后一个block的元素个数
    uint32_t blockCount{0};        // block总数
};

__aicore__ inline void Atanh(GM_ADDR x, GM_ADDR y)
{
    TPipe pipe;

    const __gm__ half *xGm = reinterpret_cast<const __gm__ half *>(x);
    __gm__ half *yGm = reinterpret_cast<__gm__ half *>(y);

    auto *tilingData = GetTilingData<TilingData>();
    uint32_t blockCount = tilingData->blockCount;
    uint32_t blockLength = tilingData->blockLength;
    uint32_t lastBlockLength = tilingData->lastBlockLength;

    // 队列申请: 1个输入队列 + 4个计算队列(每个队列深度1, 每块32个half共64B, UB占用极小)
    TQue<QuePosition::VECIN, 1> xQueue;
    TQue<QuePosition::VECOUT, 4> calcQueue;
    pipe.InitBuffer(xQueue, 1);
    pipe.InitBuffer(calcQueue, 1);

    for (uint32_t blockIdx = 0; blockIdx < blockCount; ++blockIdx) {
        // 最后一个block的长度可能不足blockLength
        uint32_t count = (blockIdx == blockCount - 1) ? lastBlockLength : blockLength;

        // 1. GM -> UB: 拷贝当前block的输入
        DataCopy(xQueue, xGm, count);

        // 2. 向量计算: atanh(x) = 0.5 * (ln(1+x) - ln(1-x))
        Adds(calcQueue[0], xQueue, 1.0f, count);      // calcQueue[0] = 1 + x
        Adds(calcQueue[1], xQueue, -1.0f, count);     // calcQueue[1] = 1 - x
        ln(calcQueue[2], calcQueue[0], count);        // calcQueue[2] = ln(1 + x)
        ln(calcQueue[3], calcQueue[1], count);        // calcQueue[3] = ln(1 - x)
        Sub(calcQueue[2], calcQueue[2], calcQueue[3], count);  // calcQueue[2] = ln(1+x) - ln(1-x)
        Muls(calcQueue[2], calcQueue[2], 0.5f, count);         // calcQueue[2] = 0.5 * (ln(1+x) - ln(1-x))

        // 3. UB -> GM: 回写当前block的结果
        DataCopy(yGm, calcQueue[2], count);

        xGm += count;
        yGm += count;
    }
}

extern "C" __aicore__ void atanh(GM_ADDR x, GM_ADDR y)
{
    Atanh(x, y);
}
