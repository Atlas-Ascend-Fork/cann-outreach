/*!
 * \file clip_by_value.h
 * \brief ClipByValue 算子 kernel 类定义
 */

#ifndef CLIPBYVALUE_H
#define CLIPBYVALUE_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "clip_by_value_tiling_data.h"
#include "clip_by_value_tiling_key.h"

namespace NsClipByValue {

using namespace AscendC;

constexpr int32_t BUFFER_NUM = 2;

template <typename T>
class ClipByValue {
public:
    __aicore__ inline ClipByValue(){};

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR clip_value_min, GM_ADDR clip_value_max, GM_ADDR y, const ClipByValueTilingData* tilingData);
    __aicore__ inline void Process();

private:
    __aicore__ inline void CopyIn(int64_t progress, int64_t currentNum);
    __aicore__ inline void CopyOut(int64_t progress, int64_t currentNum);
    __aicore__ inline void Compute(int64_t currentNum);
    // 混合拷贝：32B 对齐段走 DataCopy 快路径，非对齐尾段走字节精确 DataCopyPad
    __aicore__ inline void CopyGMToUB(LocalTensor<T>& dst, const GlobalTensor<T>& src, int64_t currentNum);
    __aicore__ inline void CopyUBToGM(const GlobalTensor<T>& dst, LocalTensor<T>& src, int64_t currentNum);

private:
    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueueX;    // x
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueueMin;  // clip_value_min
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueueMax;  // clip_value_max
    TQue<QuePosition::VECOUT, BUFFER_NUM> outputQueueY;  // y（复用为中间结果，无需 TBuf）

    GlobalTensor<T> inputGMX;
    GlobalTensor<T> inputGMMin;
    GlobalTensor<T> inputGMMax;
    GlobalTensor<T> outputGMY;

    int64_t blockLength_ = 0;
    int64_t ubLength_ = 0;
};

template <typename T>
__aicore__ inline void ClipByValue<T>::Init(GM_ADDR x, GM_ADDR clip_value_min, GM_ADDR clip_value_max, GM_ADDR y, const ClipByValueTilingData* tilingData)
{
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

    // 多核切分：三路输入与输出均从 blockFactor * blockIdx 处开始（blockFactor 已按 tile 对齐）
    int64_t offset = blockFactor * blockIdx;
    inputGMX.SetGlobalBuffer((__gm__ T*)x + offset, blockLength_);
    inputGMMin.SetGlobalBuffer((__gm__ T*)clip_value_min + offset, blockLength_);
    inputGMMax.SetGlobalBuffer((__gm__ T*)clip_value_max + offset, blockLength_);
    outputGMY.SetGlobalBuffer((__gm__ T*)y + offset, blockLength_);

    // buffer 按 32 字节数据块向上取整分配（混合拷贝的尾段不越界）
    constexpr int64_t blockElems = 32 / sizeof(T);
    int64_t ubAllocLen = ((ubLength_ + blockElems - 1) / blockElems) * blockElems;
    uint32_t bufferBytes = static_cast<uint32_t>(ubAllocLen * sizeof(T));

    pipe.InitBuffer(inputQueueX, BUFFER_NUM, bufferBytes);
    pipe.InitBuffer(inputQueueMin, BUFFER_NUM, bufferBytes);
    pipe.InitBuffer(inputQueueMax, BUFFER_NUM, bufferBytes);
    pipe.InitBuffer(outputQueueY, BUFFER_NUM, bufferBytes);
}

template <typename T>
__aicore__ inline void ClipByValue<T>::CopyGMToUB(LocalTensor<T>& dst, const GlobalTensor<T>& src, int64_t currentNum)
{
    constexpr int64_t blockElems = 32 / sizeof(T);
    if (currentNum % blockElems == 0) {
        DataCopy(dst, src, static_cast<uint32_t>(currentNum));
    } else {
        // 尾段字节精确搬运，不越界读 GM
        DataCopyExtParams copyParams{1, static_cast<uint32_t>(currentNum * sizeof(T)), 0, 0, 0};
        DataCopyPadExtParams<T> padParams{false, 0, 0, static_cast<T>(0)};
        DataCopyPad(dst, src, copyParams, padParams);
    }
}

template <typename T>
__aicore__ inline void ClipByValue<T>::CopyUBToGM(const GlobalTensor<T>& dst, LocalTensor<T>& src, int64_t currentNum)
{
    constexpr int64_t blockElems = 32 / sizeof(T);
    if (currentNum % blockElems == 0) {
        DataCopy(dst, src, static_cast<uint32_t>(currentNum));
    } else {
        DataCopyExtParams copyParams{1, static_cast<uint32_t>(currentNum * sizeof(T)), 0, 0, 0};
        DataCopyPad(dst, src, copyParams);
    }
}

template <typename T>
__aicore__ inline void ClipByValue<T>::CopyIn(int64_t progress, int64_t currentNum)
{
    LocalTensor<T> xLocal = inputQueueX.AllocTensor<T>();
    LocalTensor<T> minLocal = inputQueueMin.AllocTensor<T>();
    LocalTensor<T> maxLocal = inputQueueMax.AllocTensor<T>();
    int32_t offset = static_cast<int32_t>(progress * ubLength_);
    CopyGMToUB(xLocal, inputGMX[offset], currentNum);
    CopyGMToUB(minLocal, inputGMMin[offset], currentNum);
    CopyGMToUB(maxLocal, inputGMMax[offset], currentNum);
    inputQueueX.EnQue(xLocal);
    inputQueueMin.EnQue(minLocal);
    inputQueueMax.EnQue(maxLocal);
}

template <typename T>
__aicore__ inline void ClipByValue<T>::Compute(int64_t currentNum)
{
    LocalTensor<T> xLocal = inputQueueX.DeQue<T>();
    LocalTensor<T> minLocal = inputQueueMin.DeQue<T>();
    LocalTensor<T> maxLocal = inputQueueMax.DeQue<T>();
    LocalTensor<T> yLocal = outputQueueY.AllocTensor<T>();
    // y = max(min(x, clip_max), clip_min)：两条精确指令，输出复用为中间结果
    const uint32_t count = static_cast<uint32_t>(currentNum);
    AscendC::Min(yLocal, xLocal, maxLocal, count);   // 上界裁剪
    AscendC::Max(yLocal, yLocal, minLocal, count);   // 下界裁剪（dst==src0 原地）
    outputQueueY.EnQue(yLocal);
    inputQueueX.FreeTensor(xLocal);
    inputQueueMin.FreeTensor(minLocal);
    inputQueueMax.FreeTensor(maxLocal);
}

template <typename T>
__aicore__ inline void ClipByValue<T>::CopyOut(int64_t progress, int64_t currentNum)
{
    LocalTensor<T> yLocal = outputQueueY.DeQue<T>();
    CopyUBToGM(outputGMY[static_cast<int32_t>(progress * ubLength_)], yLocal, currentNum);
    outputQueueY.FreeTensor(yLocal);
}

template <typename T>
__aicore__ inline void ClipByValue<T>::Process()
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

} // namespace NsClipByValue
#endif // CLIPBYVALUE_H
