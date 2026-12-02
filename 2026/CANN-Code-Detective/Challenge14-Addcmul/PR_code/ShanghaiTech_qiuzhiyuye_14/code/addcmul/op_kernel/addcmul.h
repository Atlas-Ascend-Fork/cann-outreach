/*!
 * \file addcmul.h
 * \brief Addcmul 算子 kernel 类定义：y = input + value * x1 * x2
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
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueueX;
    TQue<QuePosition::VECIN, BUFFER_NUM> x1QueueX;
    TQue<QuePosition::VECIN, BUFFER_NUM> x2QueueX;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outputQueueY;
    // float16 输入时用于 fp32 中间计算的临时 buffer
    TBuf<QuePosition::VECCALC> tmpBufA;
    TBuf<QuePosition::VECCALC> tmpBufB;

    GM_ADDR inputGmAddr_;
    GM_ADDR x1GmAddr_;
    GM_ADDR x2GmAddr_;
    GM_ADDR yGmAddr_;

    GlobalTensor<T> inputGm;
    GlobalTensor<T> x1Gm;
    GlobalTensor<T> x2Gm;
    GlobalTensor<T> outputGm;

    int64_t blockStart_ = 0;   // 当前核处理区间起始元素偏移
    int64_t blockLength_ = 0;  // 当前核处理元素数量
    int64_t ubLength_ = 0;     // 单次 UB 循环元素数量
    int64_t itemSize_ = 0;     // 输入数据字节宽度
    float value_ = 1.0f;       // 标量属性 value
};

template <typename T>
__aicore__ inline void Addcmul<T>::Init(GM_ADDR input, GM_ADDR x1, GM_ADDR x2, GM_ADDR y, const AddcmulTilingData* tilingData)
{
    inputGmAddr_ = input;
    x1GmAddr_ = x1;
    x2GmAddr_ = x2;
    yGmAddr_ = y;

    int64_t blockFactor = tilingData->blockFactor;
    ubLength_ = tilingData->ubFactor;
    value_ = tilingData->value;
    itemSize_ = static_cast<int64_t>(sizeof(T));

    int64_t blockIdx = static_cast<int64_t>(GetBlockIdx());
    blockStart_ = blockIdx * blockFactor;
    blockLength_ = tilingData->totalNum - blockStart_;
    if (blockLength_ > blockFactor) {
        blockLength_ = blockFactor;
    }
    if (blockLength_ < 0) {
        blockLength_ = 0;
    }

    int64_t tileBytes = ubLength_ * itemSize_;
    pipe.InitBuffer(inputQueueX, BUFFER_NUM, tileBytes);
    pipe.InitBuffer(x1QueueX, BUFFER_NUM, tileBytes);
    pipe.InitBuffer(x2QueueX, BUFFER_NUM, tileBytes);
    pipe.InitBuffer(outputQueueY, BUFFER_NUM, tileBytes);
    if constexpr (Std::is_same<T, half>::value) {
        int64_t tmpBytes = ubLength_ * static_cast<int64_t>(sizeof(float));
        pipe.InitBuffer(tmpBufA, tmpBytes);
        pipe.InitBuffer(tmpBufB, tmpBytes);
    }
}

template <typename T>
__aicore__ inline void Addcmul<T>::CopyIn(int64_t progress, int64_t currentNum)
{
    DataCopyParams copyParams = {1, static_cast<uint16_t>(currentNum * itemSize_), 0, 0};
    DataCopyPadParams padParams = {false, 0, 0, 0};
    int64_t offset = blockStart_ + progress;

    auto inputLocal = inputQueueX.AllocTensor<T>();
    inputGm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(inputGmAddr_) + offset);
    DataCopyPad(inputLocal, inputGm, copyParams, padParams);
    inputQueueX.EnQue(inputLocal);

    auto x1Local = x1QueueX.AllocTensor<T>();
    x1Gm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x1GmAddr_) + offset);
    DataCopyPad(x1Local, x1Gm, copyParams, padParams);
    x1QueueX.EnQue(x1Local);

    auto x2Local = x2QueueX.AllocTensor<T>();
    x2Gm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x2GmAddr_) + offset);
    DataCopyPad(x2Local, x2Gm, copyParams, padParams);
    x2QueueX.EnQue(x2Local);
}

template <typename T>
__aicore__ inline void Addcmul<T>::Compute(int64_t currentNum)
{
    int32_t count = static_cast<int32_t>(currentNum);
    uint32_t castCount = static_cast<uint32_t>(currentNum);

    auto outputLocal = outputQueueY.AllocTensor<T>();
    auto inputLocal = inputQueueX.DeQue<T>();
    auto x1Local = x1QueueX.DeQue<T>();
    auto x2Local = x2QueueX.DeQue<T>();

    if constexpr (Std::is_same<T, half>::value) {
        // half 输入升压到 fp32 计算，最后一次舍位回 half，贴近高精度参考实现
        auto tmpA = tmpBufA.AllocTensor<float>();
        auto tmpB = tmpBufB.AllocTensor<float>();
        Cast(tmpA, x1Local, RoundMode::CAST_NONE, castCount);
        Cast(tmpB, x2Local, RoundMode::CAST_NONE, castCount);
        Mul(tmpA, tmpA, tmpB, count);
        Muls(tmpA, tmpA, value_, count);
        Cast(tmpB, inputLocal, RoundMode::CAST_NONE, castCount);
        Add(tmpA, tmpA, tmpB, count);
        Cast(outputLocal, tmpA, RoundMode::CAST_RINT, castCount);
        tmpBufA.FreeTensor(tmpA);
        tmpBufB.FreeTensor(tmpB);
    } else {
        Mul(outputLocal, x1Local, x2Local, count);
        Muls(outputLocal, outputLocal, value_, count);
        Add(outputLocal, outputLocal, inputLocal, count);
    }

    outputQueueY.EnQue(outputLocal);
    inputQueueX.FreeTensor(inputLocal);
    x1QueueX.FreeTensor(x1Local);
    x2QueueX.FreeTensor(x2Local);
}

template <typename T>
__aicore__ inline void Addcmul<T>::CopyOut(int64_t progress, int64_t currentNum)
{
    DataCopyParams copyParams = {1, static_cast<uint16_t>(currentNum * itemSize_), 0, 0};
    auto outputLocal = outputQueueY.DeQue<T>();
    int64_t offset = blockStart_ + progress;
    outputGm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(yGmAddr_) + offset);
    DataCopyPad(outputGm, outputLocal, copyParams);
    outputQueueY.FreeTensor(outputLocal);
}

template <typename T>
__aicore__ inline void Addcmul<T>::Process()
{
    if (blockLength_ <= 0) {
        return;
    }
    int64_t iterTimes = (blockLength_ + ubLength_ - 1) / ubLength_;
    for (int64_t i = 0; i < iterTimes; i++) {
        int64_t progress = i * ubLength_;
        int64_t remain = blockLength_ - progress;
        int64_t currentNum = ubLength_ < remain ? ubLength_ : remain;
        CopyIn(progress, currentNum);
        Compute(currentNum);
        CopyOut(progress, currentNum);
    }
}

} // namespace NsAddcmul
#endif // ADDCMUL_H
