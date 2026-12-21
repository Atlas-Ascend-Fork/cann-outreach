/*!
 * \file tanh.h
 * \brief Tanh 算子 kernel 类定义
 */

#ifndef TANH_H
#define TANH_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "tanh_tiling_data.h"
#include "tanh_tiling_key.h"

namespace NsTanh {

using namespace AscendC;

constexpr int32_t BUFFER_NUM = 2;

template <typename T>
__aicore__ inline int64_t AlignUpElem(int64_t value)
{
    constexpr int64_t align = 32 / static_cast<int64_t>(sizeof(T));
    return (value + align - 1) / align * align;
}

template <typename T>
class Tanh {
public:
    __aicore__ inline Tanh(){};

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, const TanhTilingData* tilingData);
    __aicore__ inline void Process();

private:
    __aicore__ inline void CopyIn(int64_t gmOffset, int64_t currentNum, bool isPad);
    __aicore__ inline void CopyOut(int64_t gmOffset, int64_t currentNum, bool isPad);
    __aicore__ inline void Compute(int64_t currentNum);

private:
    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueueX;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outputQueueY;
    TBuf<QuePosition::VECCALC> tmpBuffer1;
    TBuf<QuePosition::VECCALC> tmpBuffer2;

    GlobalTensor<T> inputGMX;
    GlobalTensor<T> outputGMY;

    int64_t blockLength_ = 0;
    int64_t ubLength_ = 0;
    int64_t totalNum_ = 0;
};

template <typename T>
__aicore__ inline void Tanh<T>::Init(GM_ADDR x, GM_ADDR y, const TanhTilingData* tilingData)
{
    blockLength_ = tilingData->blockFactor;
    ubLength_ = tilingData->ubFactor;
    totalNum_ = tilingData->totalNum;
    auto globalBufferLength = tilingData->totalNum;
    inputGMX.SetGlobalBuffer((__gm__ T*)x, globalBufferLength);
    outputGMY.SetGlobalBuffer((__gm__ T*)y, globalBufferLength);

    pipe.InitBuffer(inputQueueX, BUFFER_NUM, AlignUpElem<T>(ubLength_) * sizeof(T));
    pipe.InitBuffer(outputQueueY, BUFFER_NUM, AlignUpElem<T>(ubLength_) * sizeof(T));
    // tanh 计算在 float32 中间精度完成，需要临时缓冲区
    pipe.InitBuffer(tmpBuffer1, AlignUpElem<T>(ubLength_) * sizeof(float));
    if constexpr (sizeof(T) == sizeof(half)) {
        pipe.InitBuffer(tmpBuffer2, AlignUpElem<T>(ubLength_) * sizeof(float));
    }
}

template <typename T>
__aicore__ inline void Tanh<T>::CopyIn(int64_t gmOffset, int64_t currentNum, bool isPad)
{
    LocalTensor<T> inputLocal = inputQueueX.AllocTensor<T>();
    if (isPad) {
        // DataCopyPad 按字节数拷贝，非 32B 对齐的尾块自动补 0，避免 DataCopy 对非对齐计数向下取整
        DataCopyExtParams copyParams{1, static_cast<uint32_t>(currentNum * sizeof(T)), 0, 0, 0};
        DataCopyPad(inputLocal, inputGMX[gmOffset], copyParams, {false, 0, 0, 0});
    } else {
        DataCopy(inputLocal, inputGMX[gmOffset], static_cast<uint32_t>(currentNum));
    }
    inputQueueX.EnQue(inputLocal);
}

template <typename T>
__aicore__ inline void Tanh<T>::Compute(int64_t currentNum)
{
    LocalTensor<T> inputLocal = inputQueueX.DeQue<T>();
    LocalTensor<T> outputLocal = outputQueueY.AllocTensor<T>();
    LocalTensor<float> tmpLocal1 = tmpBuffer1.Get<float>();
    // y = tanh(x) = (e^(2x) - 1) / (e^(2x) + 1)
    if constexpr (sizeof(T) == sizeof(half)) {
        LocalTensor<float> tmpLocal2 = tmpBuffer2.Get<float>();
        Cast(tmpLocal1, inputLocal, RoundMode::CAST_NONE, currentNum);
        Muls(tmpLocal1, tmpLocal1, (float)2.0, currentNum);
        Exp(tmpLocal1, tmpLocal1, currentNum);
        Adds(tmpLocal2, tmpLocal1, (float)1.0, currentNum);
        Adds(tmpLocal1, tmpLocal1, (float)-1.0, currentNum);
        Div(tmpLocal1, tmpLocal1, tmpLocal2, currentNum);
        Cast(outputLocal, tmpLocal1, RoundMode::CAST_NONE, currentNum);
    } else {
        Muls(outputLocal, inputLocal, (float)2.0, currentNum);
        Exp(outputLocal, outputLocal, currentNum);
        Adds(tmpLocal1, outputLocal, (float)1.0, currentNum);
        Adds(outputLocal, outputLocal, (float)-1.0, currentNum);
        Div(outputLocal, outputLocal, tmpLocal1, currentNum);
    }
    inputQueueX.FreeTensor(inputLocal);
    outputQueueY.EnQue(outputLocal);
}

template <typename T>
__aicore__ inline void Tanh<T>::CopyOut(int64_t gmOffset, int64_t currentNum, bool isPad)
{
    LocalTensor<T> outputLocal = outputQueueY.DeQue<T>();
    if (isPad) {
        // DataCopyPad UB→GM 精确写 currentNum*sizeof(T) 字节，尾块不越界
        DataCopyExtParams copyParams{1, static_cast<uint32_t>(currentNum * sizeof(T)), 0, 0, 0};
        DataCopyPad(outputGMY[gmOffset], outputLocal, copyParams);
    } else {
        DataCopy(outputGMY[gmOffset], outputLocal, static_cast<uint32_t>(currentNum));
    }
    outputQueueY.FreeTensor(outputLocal);
}

template <typename T>
__aicore__ inline void Tanh<T>::Process()
{
    int64_t blockIdx = GetBlockIdx();
    int64_t start = blockIdx * blockLength_;
    int64_t actual = blockLength_;
    if (start + actual > totalNum_) {
        actual = totalNum_ - start;
    }
    if (actual <= 0) {
        return;
    }
    // 每次循环按 32B 对齐后的元素数计算，尾块按对齐数计算后只拷出真实个数，
    // 避免非对齐计数导致掩码边界出现错误结果
    int64_t alignedUb = AlignUpElem<T>(ubLength_);
    int64_t loopCount = actual / alignedUb;
    int64_t remain = actual % alignedUb;
    for (int64_t i = 0; i < loopCount; i++) {
        CopyIn(start + i * alignedUb, alignedUb, false);
        Compute(alignedUb);
        CopyOut(start + i * alignedUb, alignedUb, false);
    }
    if (remain > 0) {
        int64_t alignedRemain = AlignUpElem<T>(remain);
        bool isPad = (alignedRemain != remain);
        CopyIn(start + loopCount * alignedUb, remain, isPad);
        Compute(alignedRemain);
        CopyOut(start + loopCount * alignedUb, remain, isPad);
    }
}

} // namespace NsTanh
#endif // TANH_H