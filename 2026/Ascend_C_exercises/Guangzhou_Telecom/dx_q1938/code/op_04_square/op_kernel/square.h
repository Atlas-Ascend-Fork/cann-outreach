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

// 单缓冲：微秒级 ElementWise 算子，一次搬运 + 一次计算 + 一次写回，
// 不用为 double buffer 支付额外的同步与 UB 管理开销
constexpr int32_t BUFFER_NUM = 1;

constexpr int64_t ALIGN_BYTES = 32;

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

template <typename T>
__aicore__ inline void Square<T>::Init(GM_ADDR x, GM_ADDR y, const SquareTilingData* tilingData)
{
    blockLength_ = 0;
    ubLength_ = 0;
    if (tilingData == nullptr) {
        return;
    }

    const int64_t blockIdx = static_cast<int64_t>(AscendC::GetBlockIdx());
    const int64_t gmOffset = tilingData->blockFactor * blockIdx;
    const int64_t remainLength = tilingData->totalNum - gmOffset;
    if (remainLength <= 0 || tilingData->ubFactor <= 0) {
        return;
    }

    // 正常核处理 blockFactor；最后一个核只处理剩余元素
    blockLength_ = (remainLength > tilingData->blockFactor) ? tilingData->blockFactor : remainLength;
    ubLength_ = tilingData->ubFactor;

    inputGMX.SetGlobalBuffer((__gm__ T*)x + gmOffset, blockLength_);
    outputGMY.SetGlobalBuffer((__gm__ T*)y + gmOffset, blockLength_);

    // 单缓冲：输入 1 份 + 输出 1 份
    pipe.InitBuffer(inputQueueX, BUFFER_NUM, static_cast<uint32_t>(ubLength_ * sizeof(T)));
    pipe.InitBuffer(outputQueueY, BUFFER_NUM, static_cast<uint32_t>(ubLength_ * sizeof(T)));
}

template <typename T>
__aicore__ inline void Square<T>::CopyIn(int64_t progress, int64_t currentNum)
{
    LocalTensor<T> xLocal = inputQueueX.template AllocTensor<T>();
    const int64_t currentBytes = currentNum * static_cast<int64_t>(sizeof(T));
    const int64_t gmOffset = progress * ubLength_;

    if ((currentBytes & (ALIGN_BYTES - 1)) == 0) {
        // 32B 对齐走 DataCopy 快路径
        DataCopy(xLocal, inputGMX[gmOffset], static_cast<uint32_t>(currentNum));
    } else {
        // 非对齐只可能出现在尾块，用 DataCopyPad 避免越界读
        DataCopyExtParams copyParams;
        copyParams.blockCount = 1;
        copyParams.blockLen = static_cast<uint32_t>(currentBytes);
        copyParams.srcStride = 0;
        copyParams.dstStride = 0;
        copyParams.rsv = 0;

        DataCopyPadExtParams<T> padParams;
        padParams.isPad = false;
        padParams.leftPadding = 0;
        padParams.rightPadding = 0;
        padParams.paddingValue = static_cast<T>(0);

        DataCopyPad(xLocal, inputGMX[gmOffset], copyParams, padParams);
    }

    inputQueueX.EnQue(xLocal);
}

template <typename T>
__aicore__ inline void Square<T>::Compute(int64_t currentNum)
{
    LocalTensor<T> xLocal = inputQueueX.template DeQue<T>();
    LocalTensor<T> yLocal = outputQueueY.template AllocTensor<T>();

    // y = x * x
    Mul(yLocal, xLocal, xLocal, static_cast<int32_t>(currentNum));

    outputQueueY.template EnQue<T>(yLocal);
    inputQueueX.FreeTensor(xLocal);
}

template <typename T>
__aicore__ inline void Square<T>::CopyOut(int64_t progress, int64_t currentNum)
{
    LocalTensor<T> yLocal = outputQueueY.template DeQue<T>();
    const int64_t currentBytes = currentNum * static_cast<int64_t>(sizeof(T));
    const int64_t gmOffset = progress * ubLength_;

    if ((currentBytes & (ALIGN_BYTES - 1)) == 0) {
        DataCopy(outputGMY[gmOffset], yLocal, static_cast<uint32_t>(currentNum));
    } else {
        // 尾块只写有效字节，避免写坏相邻数据
        DataCopyExtParams copyParams;
        copyParams.blockCount = 1;
        copyParams.blockLen = static_cast<uint32_t>(currentBytes);
        copyParams.srcStride = 0;
        copyParams.dstStride = 0;
        copyParams.rsv = 0;

        DataCopyPad(outputGMY[gmOffset], yLocal, copyParams);
    }

    outputQueueY.FreeTensor(yLocal);
}

template <typename T>
__aicore__ inline void Square<T>::Process()
{
    if (blockLength_ <= 0 || ubLength_ <= 0) {
        return;
    }

    // Fast path：本核数据一次能装入 UB，直接一次搬运/计算/写回
    if (blockLength_ <= ubLength_) {
        CopyIn(0, blockLength_);
        Compute(blockLength_);
        CopyOut(0, blockLength_);
        return;
    }

    // 大 Tensor：完整 tile 循环 + 最后一个尾块
    const int64_t fullLoopCount = blockLength_ / ubLength_;
    const int64_t tailNum = blockLength_ - fullLoopCount * ubLength_;

    for (int64_t i = 0; i < fullLoopCount; ++i) {
        CopyIn(i, ubLength_);
        Compute(ubLength_);
        CopyOut(i, ubLength_);
    }

    if (tailNum > 0) {
        CopyIn(fullLoopCount, tailNum);
        Compute(tailNum);
        CopyOut(fullLoopCount, tailNum);
    }
}

} // namespace NsSquare
#endif // SQUARE_H
