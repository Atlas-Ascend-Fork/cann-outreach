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
    // 按 32B 对齐契约选择搬运接口：整块（对齐粒度整数倍）用 DataCopy，尾块用 DataCopyPad
    __aicore__ inline bool UseAlignedCopy(int64_t currentNum) const;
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
__aicore__ inline void Sqrt<T>::Init(GM_ADDR x, GM_ADDR y, const SqrtTilingData* tilingData)
{
    // 多核切分：按核序号计算本核 GM 起始地址与处理长度（最后一个核处理剩余部分）
    int64_t start = static_cast<int64_t>(AscendC::GetBlockIdx()) * tilingData->blockFactor;
    int64_t remain = tilingData->totalNum - start;
    this->blockLength_ = remain < tilingData->blockFactor ? remain : tilingData->blockFactor;
    // 单核内按 ubFactor 再分块，不超过本核长度
    this->ubLength_ = tilingData->ubFactor < this->blockLength_ ? tilingData->ubFactor : this->blockLength_;
    inputGMX.SetGlobalBuffer((__gm__ T*)x + start, this->blockLength_);
    outputGMY.SetGlobalBuffer((__gm__ T*)y + start, this->blockLength_);
    // 为队列分配 UB 内存
    pipe.InitBuffer(inputQueueX, BUFFER_NUM, this->ubLength_ * sizeof(T));
    pipe.InitBuffer(outputQueueY, BUFFER_NUM, this->ubLength_ * sizeof(T));
}

template <typename T>
__aicore__ inline bool Sqrt<T>::UseAlignedCopy(int64_t currentNum) const
{
    constexpr int64_t alignElems = 32 / static_cast<int64_t>(sizeof(T));
    return currentNum == this->ubLength_ && this->ubLength_ % alignElems == 0;
}

template <typename T>
__aicore__ inline void Sqrt<T>::CopyIn(int64_t progress, int64_t currentNum)
{
    LocalTensor<T> xLocal = inputQueueX.template AllocTensor<T>();
    if (UseAlignedCopy(currentNum)) {
        DataCopy(xLocal, inputGMX[progress * this->ubLength_], currentNum);
    } else {
        // 尾块：DataCopyPad 只搬运 currentNum*sizeof(T) 字节，不要求 32B 对齐
        DataCopyExtParams extParams;
        extParams.blockCount = 1;
        extParams.blockLen = currentNum * static_cast<uint32_t>(sizeof(T));
        extParams.srcStride = 0;
        extParams.dstStride = 0;
        DataCopyPadExtParams<T> padParams;
        padParams.isPad = false;
        padParams.rightPadding = 0;
        padParams.leftPadding = 0;
        padParams.padValue = 0;
        DataCopyPad(xLocal, inputGMX[progress * this->ubLength_], extParams, padParams);
    }
    inputQueueX.template EnQue<T>(xLocal);
}

template <typename T>
__aicore__ inline void Sqrt<T>::Compute(int64_t currentNum)
{
    LocalTensor<T> xLocal = inputQueueX.template DeQue<T>();
    LocalTensor<T> yLocal = outputQueueY.template AllocTensor<T>();
    // 逐元素Sqrt（逐元素平方根）计算：y[i] = Sqrt(x[i])
    AscendC::Sqrt(yLocal, xLocal, static_cast<uint32_t>(currentNum));
    outputQueueY.template EnQue<T>(yLocal);
    inputQueueX.template FreeTensor(xLocal);
}

template <typename T>
__aicore__ inline void Sqrt<T>::CopyOut(int64_t progress, int64_t currentNum)
{
    LocalTensor<T> yLocal = outputQueueY.template DeQue<T>();
    if (UseAlignedCopy(currentNum)) {
        DataCopy(outputGMY[progress * this->ubLength_], yLocal, currentNum);
    } else {
        // 尾块：DataCopyPad 只回写 currentNum*sizeof(T) 字节，不会写越界到相邻张量
        DataCopyExtParams extParams;
        extParams.blockCount = 1;
        extParams.blockLen = currentNum * static_cast<uint32_t>(sizeof(T));
        extParams.srcStride = 0;
        extParams.dstStride = 0;
        DataCopyPad(outputGMY[progress * this->ubLength_], yLocal, extParams);
    }
    outputQueueY.template FreeTensor(yLocal);
}

template <typename T>
__aicore__ inline void Sqrt<T>::Process()
{
    // 空 tensor 或多余核直接返回，防止越权
    if (this->blockLength_ <= 0 || this->ubLength_ <= 0) {
        return;
    }
    // CopyIn -> Compute -> CopyOut 三段式流水线，尾块按实际剩余元素数处理
    int64_t loopCount = (this->blockLength_ + this->ubLength_ - 1) / this->ubLength_;
    for (int64_t i = 0; i < loopCount; i++) {
        int64_t currentNum = this->ubLength_;
        int64_t tail = this->blockLength_ - i * this->ubLength_;
        if (tail < currentNum) {
            currentNum = tail;
        }
        CopyIn(i, currentNum);
        Compute(currentNum);
        CopyOut(i, currentNum);
    }
}

} // namespace NsSqrt
#endif // SQRT_H
