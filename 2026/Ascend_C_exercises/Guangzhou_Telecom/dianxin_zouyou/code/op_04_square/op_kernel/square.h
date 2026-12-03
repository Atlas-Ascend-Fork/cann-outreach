/*!
 * \file square.h
 * \brief Square 算子 kernel 类定义
 */

#ifndef SQUARE_H
#define SQUARE_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "square_tiling_data.h"
#include "square_tiling_key.h"

namespace NsSquare {

using namespace AscendC;

constexpr int32_t BUFFER_NUM = 2;

template <typename T>
class Square {
public:
    __aicore__ inline Square(){};

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, const SquareTilingData* tilingData);
    __aicore__ inline void Process();

private:
    __aicore__ inline void CopyIn(int64_t progress, int64_t currentNum);
    __aicore__ inline void CopyOut(int64_t progress, int64_t currentNum);
    __aicore__ inline void Compute(int64_t currentNum);

private:
    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueueX;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outputQueueY;

    GlobalTensor<T> inputGMX;
    GlobalTensor<T> outputGMY;

    int64_t blockLength_ = 0;
    int64_t ubLength_ = 0;
};

// Square kernel：y = x * x，逐元素平方，双缓冲流水线
template <typename T>
__aicore__ inline void Square<T>::Init(GM_ADDR x, GM_ADDR y, const SquareTilingData* tilingData)
{
    // 当前核负责的元素区间 [blockFactor * blockIdx, +blockLength_)
    int64_t remainderLength = tilingData->totalNum - tilingData->blockFactor * AscendC::GetBlockIdx();
    blockLength_ = (remainderLength > tilingData->blockFactor) ? tilingData->blockFactor : remainderLength;
    if (blockLength_ <= 0) {
        ubLength_ = 0;
        return;
    }
    ubLength_ = tilingData->ubFactor;

    inputGMX.SetGlobalBuffer((__gm__ T*)x + tilingData->blockFactor * AscendC::GetBlockIdx(), blockLength_);
    outputGMY.SetGlobalBuffer((__gm__ T*)y + tilingData->blockFactor * AscendC::GetBlockIdx(), blockLength_);

    // 双缓冲：x 2 份 + y 2 份（同址连乘复用 x buffer 作为源操作数，不申请额外源 buffer）
    pipe.InitBuffer(inputQueueX, BUFFER_NUM, ubLength_ * sizeof(T));
    pipe.InitBuffer(outputQueueY, BUFFER_NUM, ubLength_ * sizeof(T));
}

template <typename T>
__aicore__ inline void Square<T>::CopyIn(int64_t progress, int64_t currentNum)
{
    // 尾块可能非 32B 对齐，统一走 DataCopyPad（blockLen 单位为字节，Ext 版本）
    AscendC::LocalTensor<T> xLocal = inputQueueX.template AllocTensor<T>();
    AscendC::DataCopyExtParams copyParams;
    copyParams.blockCount = 1;
    copyParams.blockLen = currentNum * sizeof(T);
    copyParams.srcStride = 0;
    copyParams.dstStride = 0;
    copyParams.rsv = 0;
    AscendC::DataCopyPad(xLocal, inputGMX[progress * ubLength_], copyParams, {false, 0, 0, static_cast<T>(0)});
    inputQueueX.EnQue(xLocal);
}

template <typename T>
__aicore__ inline void Square<T>::Compute(int64_t currentNum)
{
    // 同址连乘：y = x * x，Mul(dst, src, src) 复用输入 buffer 作为两个源操作数，
    // 不申请额外源操作数 buffer
    AscendC::LocalTensor<T> xLocal = inputQueueX.template DeQue<T>();
    AscendC::LocalTensor<T> yLocal = outputQueueY.template AllocTensor<T>();
    AscendC::Mul(yLocal, xLocal, xLocal, currentNum);
    outputQueueY.template EnQue<T>(yLocal);
    inputQueueX.FreeTensor(xLocal);
}

template <typename T>
__aicore__ inline void Square<T>::CopyOut(int64_t progress, int64_t currentNum)
{
    // 尾块可能非 32B 对齐，统一走 DataCopyPad（UB→GM 无填充参数重载，框架按 blockLen 截断）
    AscendC::LocalTensor<T> yLocal = outputQueueY.template DeQue<T>();
    AscendC::DataCopyExtParams copyParams;
    copyParams.blockCount = 1;
    copyParams.blockLen = currentNum * sizeof(T);
    copyParams.srcStride = 0;
    copyParams.dstStride = 0;
    copyParams.rsv = 0;
    AscendC::DataCopyPad(outputGMY[progress * ubLength_], yLocal, copyParams);
    outputQueueY.FreeTensor(yLocal);
}

template <typename T>
__aicore__ inline void Square<T>::Process()
{
    if (blockLength_ <= 0) {
        return;
    }
    int64_t loopCount = (blockLength_ + ubLength_ - 1) / ubLength_;
    int64_t currentNum = blockLength_ - ubLength_ * (loopCount - 1);

    if (loopCount == 1) {
        // 单块：数据量不超过一个 UB 块，直接处理（无需预取）
        CopyIn(0, currentNum);
        Compute(currentNum);
        CopyOut(0, currentNum);
        return;
    }

    // 双缓冲预取流水线：计算第 i 块的同时预取第 i+1 块、写回第 i 块，
    // 实现 MTE2 / Vector / MTE3 三级硬件流水并行
    CopyIn(0, ubLength_);
    for (int64_t i = 0; i < loopCount - 1; i++) {
        int64_t tileNum = (i == loopCount - 2) ? currentNum : ubLength_;
        CopyIn(i + 1, tileNum); // MTE2: 预取下一块（与本轮 Vector 并行）
        Compute(ubLength_);      // Vector: 计算当前块（与上一轮 MTE3 并行）
        CopyOut(i, ubLength_);   // MTE3: 写回当前块（与下一轮 MTE2 并行）
    }
    Compute(currentNum); // 收尾：计算最后一个（可能非对齐的）尾块
    CopyOut(loopCount - 1, currentNum);
}

} // namespace NsSquare
#endif // SQUARE_H
