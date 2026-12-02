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
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueue;
    TQue<QuePosition::VECIN, BUFFER_NUM> x1Queue;
    TQue<QuePosition::VECIN, BUFFER_NUM> x2Queue;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outputQueue;
    // 仅 half 实例化使用：升精度到 float 的中间缓冲
    TBuf<TPosition::VECCALC> inputFloatBuf;
    TBuf<TPosition::VECCALC> x1FloatBuf;
    TBuf<TPosition::VECCALC> x2FloatBuf;

    GlobalTensor<T> inputGM;
    GlobalTensor<T> x1GM;
    GlobalTensor<T> x2GM;
    GlobalTensor<T> outputGM;

    int64_t blockLength_ = 0;
    int64_t ubLength_ = 0;
    float value_ = 1.0f;
};

// 按 progress 偏移切分 GM，初始化队列与中间缓冲
template <typename T>
__aicore__ inline void Addcmul<T>::Init(GM_ADDR input, GM_ADDR x1, GM_ADDR x2, GM_ADDR y, const AddcmulTilingData* tilingData)
{
    const int64_t blockIdx = static_cast<int64_t>(GetBlockIdx());
    const int64_t globalOffset = blockIdx * tilingData->blockFactor;
    const int64_t remain = tilingData->totalNum - globalOffset;
    this->blockLength_ = (remain < tilingData->blockFactor) ? remain : tilingData->blockFactor;
    this->ubLength_ = tilingData->ubFactor;
    this->value_ = tilingData->value;

    inputGM.SetGlobalBuffer((__gm__ T*)input + globalOffset, this->blockLength_);
    x1GM.SetGlobalBuffer((__gm__ T*)x1 + globalOffset, this->blockLength_);
    x2GM.SetGlobalBuffer((__gm__ T*)x2 + globalOffset, this->blockLength_);
    outputGM.SetGlobalBuffer((__gm__ T*)y + globalOffset, this->blockLength_);

    pipe.InitBuffer(inputQueue, BUFFER_NUM, this->ubLength_ * sizeof(T));
    pipe.InitBuffer(x1Queue, BUFFER_NUM, this->ubLength_ * sizeof(T));
    pipe.InitBuffer(x2Queue, BUFFER_NUM, this->ubLength_ * sizeof(T));
    pipe.InitBuffer(outputQueue, BUFFER_NUM, this->ubLength_ * sizeof(T));
    if constexpr (std::is_same<T, half>::value) {
        pipe.InitBuffer(inputFloatBuf, this->ubLength_ * sizeof(float));
        pipe.InitBuffer(x1FloatBuf, this->ubLength_ * sizeof(float));
        pipe.InitBuffer(x2FloatBuf, this->ubLength_ * sizeof(float));
    }
}

// GM -> UB，DataCopyPad 按精确字节数搬运，尾块不对齐也不会被截断
template <typename T>
__aicore__ inline void Addcmul<T>::CopyIn(int64_t progress, int64_t currentNum)
{
    const uint32_t byteLen = static_cast<uint32_t>(currentNum * static_cast<int64_t>(sizeof(T)));
    const DataCopyExtParams copyParams{1, byteLen, 0, 0, 0};
    const DataCopyPadExtParams<T> padParams{false, 0, 0, static_cast<T>(0)};

    LocalTensor<T> inputLocal = inputQueue.AllocTensor<T>();
    DataCopyPad(inputLocal, inputGM[progress], copyParams, padParams);
    inputQueue.EnQue(inputLocal);

    LocalTensor<T> x1Local = x1Queue.AllocTensor<T>();
    DataCopyPad(x1Local, x1GM[progress], copyParams, padParams);
    x1Queue.EnQue(x1Local);

    LocalTensor<T> x2Local = x2Queue.AllocTensor<T>();
    DataCopyPad(x2Local, x2GM[progress], copyParams, padParams);
    x2Queue.EnQue(x2Local);
}

// y = input + value * x1 * x2；half 先升精度到 float 计算，再以 RINT 转回
template <typename T>
__aicore__ inline void Addcmul<T>::Compute(int64_t currentNum)
{
    const int32_t count = static_cast<int32_t>(currentNum);
    LocalTensor<T> inputLocal = inputQueue.DeQue<T>();
    LocalTensor<T> x1Local = x1Queue.DeQue<T>();
    LocalTensor<T> x2Local = x2Queue.DeQue<T>();
    LocalTensor<T> yLocal = outputQueue.AllocTensor<T>();

    if constexpr (std::is_same<T, half>::value) {
        LocalTensor<float> inputF = inputFloatBuf.Get<float>();
        LocalTensor<float> x1F = x1FloatBuf.Get<float>();
        LocalTensor<float> x2F = x2FloatBuf.Get<float>();
        Cast(inputF, inputLocal, RoundMode::CAST_NONE, static_cast<uint32_t>(count));
        Cast(x1F, x1Local, RoundMode::CAST_NONE, static_cast<uint32_t>(count));
        Cast(x2F, x2Local, RoundMode::CAST_NONE, static_cast<uint32_t>(count));
        Muls(x1F, x1F, value_, count);
        Mul(x1F, x1F, x2F, count);
        Add(inputF, inputF, x1F, count);
        Cast(yLocal, inputF, RoundMode::CAST_RINT, static_cast<uint32_t>(count));
    } else {
        Muls(x1Local, x1Local, value_, count);
        Mul(x1Local, x1Local, x2Local, count);
        Add(yLocal, inputLocal, x1Local, count);
    }

    inputQueue.FreeTensor(inputLocal);
    x1Queue.FreeTensor(x1Local);
    x2Queue.FreeTensor(x2Local);
    outputQueue.EnQue(yLocal);
}

// UB -> GM，DataCopyPad 按精确字节数写出，不会越界写尾块
template <typename T>
__aicore__ inline void Addcmul<T>::CopyOut(int64_t progress, int64_t currentNum)
{
    const uint32_t byteLen = static_cast<uint32_t>(currentNum * static_cast<int64_t>(sizeof(T)));
    const DataCopyExtParams copyParams{1, byteLen, 0, 0, 0};

    LocalTensor<T> yLocal = outputQueue.DeQue<T>();
    DataCopyPad(outputGM[progress], yLocal, copyParams);
    outputQueue.FreeTensor(yLocal);
}

template <typename T>
__aicore__ inline void Addcmul<T>::Process()
{
    int64_t progress = 0;
    while (progress < this->blockLength_) {
        const int64_t remain = this->blockLength_ - progress;
        const int64_t currentNum = (remain < this->ubLength_) ? remain : this->ubLength_;
        CopyIn(progress, currentNum);
        Compute(currentNum);
        CopyOut(progress, currentNum);
        progress += currentNum;
    }
}

} // namespace NsAddcmul
#endif // ADDCMUL_H
