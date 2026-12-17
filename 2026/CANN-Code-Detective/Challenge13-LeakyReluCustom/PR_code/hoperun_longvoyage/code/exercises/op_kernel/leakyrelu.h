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

constexpr int32_t BUFFER_NUM = 2;  // 每队列 buffer 块数（双缓冲）

template <typename T>
class Leakyrelu {
public:
    __aicore__ inline Leakyrelu(){};

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, const LeakyreluTilingData* tilingData);
    __aicore__ inline void Process();

private:
    __aicore__ inline void CopyIn(int64_t offset, int64_t currentNum);
    __aicore__ inline void CopyOut(int64_t offset, int64_t currentNum);
    __aicore__ inline void Compute(int64_t currentNum);

private:
    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueueX;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outputQueueY;
    TBuf<TPosition::VECCALC> floatBufX;  // fp16 升精度中间缓冲
    TBuf<TPosition::VECCALC> floatBufY;  // fp16 升精度中间缓冲

    GlobalTensor<T> inputGMX;
    GlobalTensor<T> outputGMY;

    int64_t blockLength_ = 0;
    int64_t ubLength_ = 0;
    float negativeSlope_ = 0.01f;
};

template <typename T>
__aicore__ inline void Leakyrelu<T>::Init(GM_ADDR x, GM_ADDR y, const LeakyreluTilingData* tilingData)
{
    const int64_t blockIdx = static_cast<int64_t>(AscendC::GetBlockIdx());
    const int64_t blockFactor = tilingData->blockFactor;
    const int64_t totalNum = tilingData->totalNum;

    // 多核切分：第 blockIdx 个核负责 [blockIdx * blockFactor, ...) 区间，
    // 最后一个核按剩余元素数截断，避免越界
    blockLength_ = totalNum - blockIdx * blockFactor;
    if (blockLength_ > blockFactor) {
        blockLength_ = blockFactor;
    }
    if (blockLength_ < 0) {
        blockLength_ = 0;
    }

    ubLength_ = tilingData->ubFactor;
    if (ubLength_ <= 0) {
        ubLength_ = 16;  // 兜底，正常由 tiling 保证为正且 32B 对齐
    }
    negativeSlope_ = tilingData->negativeSlope;

    const int64_t startOffset = blockIdx * blockFactor;
    inputGMX.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x) + startOffset, blockLength_);
    outputGMY.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(y) + startOffset, blockLength_);

    if (blockLength_ > 0) {
        pipe.InitBuffer(inputQueueX, BUFFER_NUM, ubLength_ * static_cast<int64_t>(sizeof(T)));
        pipe.InitBuffer(outputQueueY, BUFFER_NUM, ubLength_ * static_cast<int64_t>(sizeof(T)));
        if constexpr (sizeof(T) != sizeof(float)) {
            pipe.InitBuffer(floatBufX, ubLength_ * static_cast<int64_t>(sizeof(float)));
            pipe.InitBuffer(floatBufY, ubLength_ * static_cast<int64_t>(sizeof(float)));
        }
    }
}

template <typename T>
__aicore__ inline void Leakyrelu<T>::CopyIn(int64_t offset, int64_t currentNum)
{
    LocalTensor<T> xLocal = inputQueueX.AllocTensor<T>();
    constexpr int64_t alignElem = 32 / static_cast<int64_t>(sizeof(T));
    if ((offset % alignElem == 0) && (currentNum % alignElem == 0)) {
        DataCopy(xLocal, inputGMX[offset], static_cast<uint32_t>(currentNum));
    } else {
        // 尾块非 32B 对齐时使用 DataCopyPad，只搬运实际元素
        DataCopyExtParams copyParams{1, static_cast<uint32_t>(currentNum * static_cast<int64_t>(sizeof(T))),
                                     0, 0, 0};
        DataCopyPadExtParams<T> padParams{false, 0, 0, static_cast<T>(0)};
        DataCopyPad(xLocal, inputGMX[offset], copyParams, padParams);
    }
    inputQueueX.EnQue(xLocal);
}

template <typename T>
__aicore__ inline void Leakyrelu<T>::Compute(int64_t currentNum)
{
    const int32_t count = static_cast<int32_t>(currentNum);
    LocalTensor<T> xLocal = inputQueueX.DeQue<T>();
    LocalTensor<T> yLocal = outputQueueY.AllocTensor<T>();

    // y = max(x, 0) + negative_slope * min(x, 0)
    if constexpr (sizeof(T) == sizeof(float)) {
        Maxs(yLocal, xLocal, 0.0f, count);
        Mins(xLocal, xLocal, 0.0f, count);
        Muls(xLocal, xLocal, negativeSlope_, count);
        Add(yLocal, yLocal, xLocal, count);
    } else {
        // fp16/bf16 升到 float32 计算后再转回，避免低精度乘法误差超出容差
        LocalTensor<float> xf = floatBufX.Get<float>();
        LocalTensor<float> yf = floatBufY.Get<float>();
        Cast(xf, xLocal, RoundMode::CAST_NONE, count);
        Maxs(yf, xf, 0.0f, count);
        Mins(xf, xf, 0.0f, count);
        Muls(xf, xf, negativeSlope_, count);
        Add(yf, yf, xf, count);
        Cast(yLocal, yf, RoundMode::CAST_RINT, count);
    }

    outputQueueY.EnQue(yLocal);
    inputQueueX.FreeTensor(xLocal);
}

template <typename T>
__aicore__ inline void Leakyrelu<T>::CopyOut(int64_t offset, int64_t currentNum)
{
    LocalTensor<T> yLocal = outputQueueY.DeQue<T>();
    constexpr int64_t alignElem = 32 / static_cast<int64_t>(sizeof(T));
    if ((offset % alignElem == 0) && (currentNum % alignElem == 0)) {
        DataCopy(outputGMY[offset], yLocal, static_cast<uint32_t>(currentNum));
    } else {
        DataCopyExtParams copyParams{1, static_cast<uint32_t>(currentNum * static_cast<int64_t>(sizeof(T))),
                                     0, 0, 0};
        DataCopyPad(outputGMY[offset], yLocal, copyParams);
    }
    outputQueueY.FreeTensor(yLocal);
}

template <typename T>
__aicore__ inline void Leakyrelu<T>::Process()
{
    if (blockLength_ <= 0) {
        return;
    }
    int64_t offset = 0;
    while (offset < blockLength_) {
        int64_t currentNum = blockLength_ - offset;
        if (currentNum > ubLength_) {
            currentNum = ubLength_;
        }
        CopyIn(offset, currentNum);
        Compute(currentNum);
        CopyOut(offset, currentNum);
        offset += currentNum;
    }
}

} // namespace NsLeakyrelu
#endif // LEAKYRELU_H
