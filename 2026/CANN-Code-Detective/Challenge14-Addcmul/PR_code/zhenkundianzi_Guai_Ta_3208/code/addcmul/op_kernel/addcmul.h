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

    __aicore__ inline void Init(GM_ADDR input, GM_ADDR x1, GM_ADDR x2, GM_ADDR y,
                                const AddcmulTilingData* tilingData);
    __aicore__ inline void Process();

private:
    __aicore__ inline void CopyIn(int64_t progress, int64_t currentNum);
    __aicore__ inline void CopyOut(int64_t progress, int64_t currentNum);
    __aicore__ inline void Compute(int64_t currentNum);

private:
    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueueX;
    TQue<QuePosition::VECIN, BUFFER_NUM> x1Queue;
    TQue<QuePosition::VECIN, BUFFER_NUM> x2Queue;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outputQueueY;

    GlobalTensor<T> inputGMX;
    GlobalTensor<T> x1GMX;
    GlobalTensor<T> x2GMX;
    GlobalTensor<T> outputGMY;

    int64_t blockLength_ = 0;
    int64_t ubLength_ = 0;
    float value_ = 1.0f;
};

template <typename T>
__aicore__ inline void Addcmul<T>::Init(GM_ADDR input, GM_ADDR x1, GM_ADDR x2, GM_ADDR y,
                                        const AddcmulTilingData* tilingData)
{
    int64_t blockIdx = GetBlockIdx();
    int64_t offset = blockIdx * tilingData->blockFactor;
    int64_t remain = tilingData->totalNum - offset;
    blockLength_ = remain > 0 ? (remain < tilingData->blockFactor ? remain : tilingData->blockFactor) : 0;
    ubLength_ = tilingData->ubFactor;
    value_ = tilingData->value;

    if (blockLength_ > 0) {
        inputGMX.SetGlobalBuffer((__gm__ T*)input + offset, blockLength_);
        x1GMX.SetGlobalBuffer((__gm__ T*)x1 + offset, blockLength_);
        x2GMX.SetGlobalBuffer((__gm__ T*)x2 + offset, blockLength_);
        outputGMY.SetGlobalBuffer((__gm__ T*)y + offset, blockLength_);
    }

    pipe.InitBuffer(inputQueueX, BUFFER_NUM, ubLength_ * sizeof(T));
    pipe.InitBuffer(x1Queue, BUFFER_NUM, ubLength_ * sizeof(T));
    pipe.InitBuffer(x2Queue, BUFFER_NUM, ubLength_ * sizeof(T));
    pipe.InitBuffer(outputQueueY, BUFFER_NUM, ubLength_ * sizeof(T));
}

template <typename T>
__aicore__ inline void Addcmul<T>::CopyIn(int64_t progress, int64_t currentNum)
{
    LocalTensor<T> inputLocal = inputQueueX.AllocTensor<T>();
    LocalTensor<T> x1Local = x1Queue.AllocTensor<T>();
    LocalTensor<T> x2Local = x2Queue.AllocTensor<T>();

    constexpr int64_t alignElem = 32 / sizeof(T);
    if (currentNum % alignElem == 0) {
        DataCopy(inputLocal, inputGMX[progress], currentNum);
        DataCopy(x1Local, x1GMX[progress], currentNum);
        DataCopy(x2Local, x2GMX[progress], currentNum);
    } else {
        DataCopyExtParams copyParams{
            1, static_cast<uint32_t>(currentNum * sizeof(T)), 0, 0, 0};
        DataCopyPadExtParams<T> padParams{false, 0, 0, 0};
        DataCopyPad(inputLocal, inputGMX[progress], copyParams, padParams);
        DataCopyPad(x1Local, x1GMX[progress], copyParams, padParams);
        DataCopyPad(x2Local, x2GMX[progress], copyParams, padParams);
    }

    inputQueueX.EnQue(inputLocal);
    x1Queue.EnQue(x1Local);
    x2Queue.EnQue(x2Local);
}

template <typename T>
__aicore__ inline void Addcmul<T>::Compute(int64_t currentNum)
{
    LocalTensor<T> inputLocal = inputQueueX.DeQue<T>();
    LocalTensor<T> x1Local = x1Queue.DeQue<T>();
    LocalTensor<T> x2Local = x2Queue.DeQue<T>();
    LocalTensor<T> yLocal = outputQueueY.AllocTensor<T>();

    T valueT = static_cast<T>(value_);

    // y = input + value * x1 * x2
    Mul(x1Local, x1Local, x2Local, currentNum);
    Muls(x1Local, x1Local, valueT, currentNum);
    Add(yLocal, inputLocal, x1Local, currentNum);

    outputQueueY.EnQue(yLocal);

    inputQueueX.FreeTensor(inputLocal);
    x1Queue.FreeTensor(x1Local);
    x2Queue.FreeTensor(x2Local);
}

template <typename T>
__aicore__ inline void Addcmul<T>::CopyOut(int64_t progress, int64_t currentNum)
{
    LocalTensor<T> yLocal = outputQueueY.DeQue<T>();

    constexpr int64_t alignElem = 32 / sizeof(T);
    if (currentNum % alignElem == 0) {
        DataCopy(outputGMY[progress], yLocal, currentNum);
    } else {
        DataCopyExtParams copyParams{
            1, static_cast<uint32_t>(currentNum * sizeof(T)), 0, 0, 0};
        DataCopyPad(outputGMY[progress], yLocal, copyParams);
    }

    outputQueueY.FreeTensor(yLocal);
}

template <typename T>
__aicore__ inline void Addcmul<T>::Process()
{
    for (int64_t i = 0; i < blockLength_; i += ubLength_) {
        int64_t currentNum = (blockLength_ - i < ubLength_) ? (blockLength_ - i) : ubLength_;
        CopyIn(i, currentNum);
        Compute(currentNum);
        CopyOut(i, currentNum);
    }
}

} // namespace NsAddcmul
#endif // ADDCMUL_H