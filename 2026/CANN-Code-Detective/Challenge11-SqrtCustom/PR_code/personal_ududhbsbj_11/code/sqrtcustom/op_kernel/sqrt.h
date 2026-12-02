/*!
 * \file sqrt.h
 * \brief Sqrt 算子 kernel 类定义
 */

#ifndef SQRT_H
#define SQRT_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "sqrt_tiling_data.h"
#include "sqrt_tiling_key.h"

namespace NsSqrt {

using namespace AscendC;

constexpr int32_t BUFFER_NUM = 2;

template <typename T>
class Sqrt {
public:
    __aicore__ inline Sqrt(){};

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, const SqrtTilingData* tilingData);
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

// Sqrt 算子 kernel 实现：CopyIn -> Compute -> CopyOut 三段式流水，多核切分 + UB 双缓冲
template <typename T>
__aicore__ inline void Sqrt<T>::Init(GM_ADDR x, GM_ADDR y, const SqrtTilingData* tilingData)
{
    int64_t totalNum = tilingData->totalNum;
    int64_t blockFactor = tilingData->blockFactor;
    int64_t ubFactor = tilingData->ubFactor;
    int64_t blockIdx = GetBlockIdx();

    // 按核索引计算本核负责的数据区间 [startOffset, endOffset)
    int64_t startOffset = blockIdx * blockFactor;
    if (startOffset > totalNum) {
        startOffset = totalNum;
    }

    int64_t endOffset = startOffset + blockFactor;
    if (endOffset > totalNum) {
        endOffset = totalNum;
    }

    blockLength_ = endOffset - startOffset;
    ubLength_ = ubFactor;

    // 设置每个核的 Global Memory 起始地址（多核切分）
    inputGMX.SetGlobalBuffer((__gm__ T*)x + startOffset, blockLength_);
    outputGMY.SetGlobalBuffer((__gm__ T*)y + startOffset, blockLength_);

    // 为输入/输出队列分配 UB 内存（双缓冲）
    pipe.InitBuffer(inputQueueX, BUFFER_NUM, ubLength_ * sizeof(T));
    pipe.InitBuffer(outputQueueY, BUFFER_NUM, ubLength_ * sizeof(T));
}

template <typename T>
__aicore__ inline void Sqrt<T>::CopyIn(int64_t progress, int64_t currentNum)
{
    LocalTensor<T> xLocal = inputQueueX.AllocTensor<T>();
    if ((currentNum * static_cast<int64_t>(sizeof(T))) % 32 != 0) {
        // 尾块不足 32B 对齐时，DataCopy 会按整块搬运导致 GM 越界读写；
        // 改用 DataCopyPad 由硬件按真实字节数补齐（blockLen 单位为字节）
        AscendC::DataCopyExtParams copyParams{1, static_cast<uint32_t>(currentNum * sizeof(T)), 0, 0, 0};
        AscendC::DataCopyPadExtParams<T> padParams{false, 0, 0, 0};
        AscendC::DataCopyPad(xLocal, inputGMX[progress], copyParams, padParams);
    } else {
        AscendC::DataCopy(xLocal, inputGMX[progress], currentNum);
    }
    inputQueueX.EnQue(xLocal);
}

template <typename T>
__aicore__ inline void Sqrt<T>::Compute(int64_t currentNum)
{
    LocalTensor<T> xLocal = inputQueueX.DeQue<T>();
    LocalTensor<T> yLocal = outputQueueY.AllocTensor<T>();

    AscendC::Sqrt(yLocal, xLocal, currentNum);

    outputQueueY.EnQue(yLocal);
    inputQueueX.FreeTensor(xLocal);
}

template <typename T>
__aicore__ inline void Sqrt<T>::CopyOut(int64_t progress, int64_t currentNum)
{
    LocalTensor<T> yLocal = outputQueueY.DeQue<T>();
    if ((currentNum * static_cast<int64_t>(sizeof(T))) % 32 != 0) {
        // 只写回真实长度，避免把 UB 补齐数据写进相邻 GM 区域
        AscendC::DataCopyExtParams copyParams{1, static_cast<uint32_t>(currentNum * sizeof(T)), 0, 0, 0};
        AscendC::DataCopyPad(outputGMY[progress], yLocal, copyParams);
    } else {
        AscendC::DataCopy(outputGMY[progress], yLocal, currentNum);
    }
    outputQueueY.FreeTensor(yLocal);
}

template <typename T>
__aicore__ inline void Sqrt<T>::Process()
{
    if (blockLength_ <= 0 || ubLength_ <= 0) {
        return;
    }

    // 按 ubLength_ 分块循环处理本核数据，最后一块不足 ubLength_ 时按剩余量处理
    for (int64_t offset = 0; offset < blockLength_; offset += ubLength_) {
        int64_t currentNum = blockLength_ - offset;
        if (currentNum > ubLength_) {
            currentNum = ubLength_;
        }

        CopyIn(offset, currentNum);
        Compute(currentNum);
        CopyOut(offset, currentNum);
    }
}

} // namespace NsSqrt
#endif // SQRT_H
