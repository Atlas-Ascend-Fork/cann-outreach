/*!
 * \file leakyrelu.h
 * \brief Leakyrelu 算子 kernel 类定义
 */

#ifndef LEAKYRELU_H
#define LEAKYRELU_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "leakyrelu_tiling_data.h"
#include "leakyrelu_tiling_key.h"

namespace NsLeakyrelu {

using namespace AscendC;

constexpr int32_t BUFFER_NUM = 2;

template <typename T>
class Leakyrelu {
public:
    __aicore__ inline Leakyrelu(){};

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, const LeakyreluTilingData* tilingData);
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
    float negativeSlope_ = 0.01f; // 负半轴斜率，来自 tilingData（属性 negative_slope）
};

template <typename T>
__aicore__ inline void Leakyrelu<T>::Init(GM_ADDR x, GM_ADDR y, const LeakyreluTilingData* tilingData)
{
    negativeSlope_ = tilingData->negativeSlope;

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

    // 多核切分：每核从 blockFactor * blockIdx 处开始（blockFactor 已按 32 字节对齐）
    inputGMX.SetGlobalBuffer((__gm__ T*)x + blockFactor * blockIdx, blockLength_);
    outputGMY.SetGlobalBuffer((__gm__ T*)y + blockFactor * blockIdx, blockLength_);

    // buffer 按 32 字节数据块向上取整分配，保证尾部对齐拷贝不越界
    constexpr int64_t blockElems = 32 / sizeof(T);
    int64_t ubAllocLen = ((ubLength_ + blockElems - 1) / blockElems) * blockElems;

    pipe.InitBuffer(inputQueueX, BUFFER_NUM, static_cast<uint32_t>(ubAllocLen * sizeof(T)));
    pipe.InitBuffer(outputQueueY, BUFFER_NUM, static_cast<uint32_t>(ubAllocLen * sizeof(T)));
}

template <typename T>
__aicore__ inline void Leakyrelu<T>::CopyIn(int64_t progress, int64_t currentNum)
{
    LocalTensor<T> xLocal = inputQueueX.AllocTensor<T>();
    // DataCopy 按元素个数拷贝，要求 32 字节对齐；尾部向上取整到整块
    // （仅末核尾部会多读不足 32 字节，位于设备内存 512 字节对齐的分配余量内）
    constexpr int64_t blockElems = 32 / sizeof(T);
    int64_t copyNum = ((currentNum + blockElems - 1) / blockElems) * blockElems;
    DataCopy(xLocal, inputGMX[static_cast<int32_t>(progress * ubLength_)],
             static_cast<uint32_t>(copyNum));
    inputQueueX.EnQue(xLocal);
}

template <typename T>
__aicore__ inline void Leakyrelu<T>::Compute(int64_t currentNum)
{
    LocalTensor<T> xLocal = inputQueueX.DeQue<T>();
    LocalTensor<T> yLocal = outputQueueY.AllocTensor<T>();
    // y = max(x, 0) + negativeSlope * min(x, 0)，全部向量化指令，无标量读写
    const T slope = static_cast<T>(negativeSlope_);
    const uint32_t count = static_cast<uint32_t>(currentNum);
    AscendC::Maxs(yLocal, xLocal, static_cast<T>(0), count); // y = max(x, 0)
    AscendC::Mins(xLocal, xLocal, static_cast<T>(0), count); // x = min(x, 0)，原地复用输入缓冲（随后释放）
    AscendC::Muls(xLocal, xLocal, slope, count);             // x = negativeSlope * min(x, 0)
    AscendC::Add(yLocal, yLocal, xLocal, count);             // y = max(x, 0) + negativeSlope * min(x, 0)
    outputQueueY.EnQue(yLocal);
    inputQueueX.FreeTensor(xLocal);
}

template <typename T>
__aicore__ inline void Leakyrelu<T>::CopyOut(int64_t progress, int64_t currentNum)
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
__aicore__ inline void Leakyrelu<T>::Process()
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

} // namespace NsLeakyrelu
#endif // LEAKYRELU_H
