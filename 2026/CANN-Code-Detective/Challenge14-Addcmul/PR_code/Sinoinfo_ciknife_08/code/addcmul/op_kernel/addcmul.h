/*!
 * \file addcmul.h
 * \brief Addcmul 算子 kernel 类定义
 */

#ifndef ADDCMUL_H
#define ADDCMUL_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "addcmul_tiling_data.h"
#include "addcmul_tiling_key.h"

namespace NsAddcmul {

using namespace AscendC;

constexpr int32_t BUFFER_NUM = 2;

template <typename T>
class Addcmul {
public:
    __aicore__ inline Addcmul(){};

    __aicore__ inline void Init(GM_ADDR input, GM_ADDR x1, GM_ADDR x2, GM_ADDR y, const AddcmulTilingData* tilingData);
    __aicore__ inline void Process();

private:
    __aicore__ inline void CopyIn(int64_t progress, int64_t currentNum);
    __aicore__ inline void CopyOut(int64_t progress, int64_t currentNum);
    __aicore__ inline void Compute(int64_t currentNum);

private:
    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueueX;  // input
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueueX1; // x1
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueueX2; // x2
    TQue<QuePosition::VECOUT, BUFFER_NUM> outputQueueY;

    GlobalTensor<T> inputGMX;  // input
    GlobalTensor<T> inputGMX1; // x1
    GlobalTensor<T> inputGMX2; // x2
    GlobalTensor<T> outputGMY;

    int64_t blockLength_ = 0;
    int64_t ubLength_ = 0;
    float value_ = 1.0f; // 乘法缩放系数，来自 tilingData（属性 value）
};

template <typename T>
__aicore__ inline void Addcmul<T>::Init(GM_ADDR input, GM_ADDR x1, GM_ADDR x2, GM_ADDR y,
                                        const AddcmulTilingData* tilingData)
{
    value_ = tilingData->value;

    int64_t blockIdx = AscendC::GetBlockIdx();
    int64_t blockFactor = tilingData->blockFactor;

    // 本核实际处理的元素数：尾核可能不足 blockFactor
    blockLength_ = tilingData->totalNum - blockFactor * blockIdx;
    blockLength_ = (blockLength_ > blockFactor) ? blockFactor : blockLength_;
    blockLength_ = (blockLength_ > 0) ? blockLength_ : 0;

    // 单次 UB 循环处理的元素数
    int64_t ubFactor = tilingData->ubFactor;
    ubLength_ = ((ubFactor > 0) && (ubFactor < blockLength_)) ? ubFactor : blockLength_;

    if (blockLength_ == 0) {
        return; // 本核无数据
    }

    // 多核切分：三路输入与输出均从 blockFactor * blockIdx 处开始（blockFactor 已按 32 字节对齐）
    int64_t offset = blockFactor * blockIdx;
    inputGMX.SetGlobalBuffer((__gm__ T*)input + offset, blockLength_);
    inputGMX1.SetGlobalBuffer((__gm__ T*)x1 + offset, blockLength_);
    inputGMX2.SetGlobalBuffer((__gm__ T*)x2 + offset, blockLength_);
    outputGMY.SetGlobalBuffer((__gm__ T*)y + offset, blockLength_);

    // buffer 按 32 字节数据块向上取整分配，保证尾部对齐拷贝不越界
    constexpr int64_t blockElems = 32 / sizeof(T);
    int64_t ubAllocLen = ((ubLength_ + blockElems - 1) / blockElems) * blockElems;
    uint32_t bufferBytes = static_cast<uint32_t>(ubAllocLen * sizeof(T));

    pipe.InitBuffer(inputQueueX, BUFFER_NUM, bufferBytes);
    pipe.InitBuffer(inputQueueX1, BUFFER_NUM, bufferBytes);
    pipe.InitBuffer(inputQueueX2, BUFFER_NUM, bufferBytes);
    pipe.InitBuffer(outputQueueY, BUFFER_NUM, bufferBytes);
}

template <typename T>
__aicore__ inline void Addcmul<T>::CopyIn(int64_t progress, int64_t currentNum)
{
    LocalTensor<T> inputLocal = inputQueueX.AllocTensor<T>();
    LocalTensor<T> x1Local = inputQueueX1.AllocTensor<T>();
    LocalTensor<T> x2Local = inputQueueX2.AllocTensor<T>();
    // DataCopy 按元素个数拷贝，要求 32 字节对齐；尾部向上取整到整块
    // （仅末核尾部会多读不足 32 字节，位于设备内存 512 字节对齐的分配余量内）
    constexpr int64_t blockElems = 32 / sizeof(T);
    int64_t copyNum = ((currentNum + blockElems - 1) / blockElems) * blockElems;
    int32_t offset = static_cast<int32_t>(progress * ubLength_);
    DataCopy(inputLocal, inputGMX[offset], static_cast<uint32_t>(copyNum));
    DataCopy(x1Local, inputGMX1[offset], static_cast<uint32_t>(copyNum));
    DataCopy(x2Local, inputGMX2[offset], static_cast<uint32_t>(copyNum));
    inputQueueX.EnQue(inputLocal);
    inputQueueX1.EnQue(x1Local);
    inputQueueX2.EnQue(x2Local);
}

template <typename T>
__aicore__ inline void Addcmul<T>::Compute(int64_t currentNum)
{
    LocalTensor<T> inputLocal = inputQueueX.DeQue<T>();
    LocalTensor<T> x1Local = inputQueueX1.DeQue<T>();
    LocalTensor<T> x2Local = inputQueueX2.DeQue<T>();
    LocalTensor<T> yLocal = outputQueueY.AllocTensor<T>();
    // y = input + value * x1 * x2，Mul/Mul/Add + Duplicate 复合计算，全向量化、无标量读写
    const uint32_t count = static_cast<uint32_t>(currentNum);
    AscendC::Mul(yLocal, x1Local, x2Local, count);              // y = x1 * x2
    AscendC::Duplicate(x1Local, static_cast<T>(value_), count); // 复用 x1 缓冲广播 value（Mul 已消费完 x1）
    AscendC::Mul(yLocal, yLocal, x1Local, count);               // y = value * x1 * x2（dst 复用 src0）
    AscendC::Add(yLocal, inputLocal, yLocal, count);            // y = input + value * x1 * x2（dst 复用 src1）
    outputQueueY.EnQue(yLocal);
    inputQueueX.FreeTensor(inputLocal);
    inputQueueX1.FreeTensor(x1Local);
    inputQueueX2.FreeTensor(x2Local);
}

template <typename T>
__aicore__ inline void Addcmul<T>::CopyOut(int64_t progress, int64_t currentNum)
{
    LocalTensor<T> yLocal = outputQueueY.DeQue<T>();
    // 搬出同样按 32 字节对齐的整块拷贝，尾部多写部分位于分配余量内，不影响有效数据
    constexpr int64_t blockElems = 32 / sizeof(T);
    int64_t copyNum = ((currentNum + blockElems - 1) / blockElems) * blockElems;
    DataCopy(outputGMY[static_cast<int32_t>(progress * ubLength_)], yLocal,
             static_cast<uint32_t>(copyNum));
    outputQueueY.FreeTensor(yLocal);
}

template <typename T>
__aicore__ inline void Addcmul<T>::Process()
{
    if ((blockLength_ <= 0) || (ubLength_ <= 0)) {
        return;
    }
    // 三段式流水 + 双缓冲：MTE2/Vector/MTE3 跨迭代并行
    int64_t loopCount = (blockLength_ + ubLength_ - 1) / ubLength_;
    for (int64_t progress = 0; progress < loopCount; progress++) {
        int64_t currentNum = blockLength_ - progress * ubLength_;
        currentNum = (currentNum > ubLength_) ? ubLength_ : currentNum;
        CopyIn(progress, currentNum);
        Compute(currentNum);
        CopyOut(progress, currentNum);
    }
}

} // namespace NsAddcmul
#endif // ADDCMUL_H
