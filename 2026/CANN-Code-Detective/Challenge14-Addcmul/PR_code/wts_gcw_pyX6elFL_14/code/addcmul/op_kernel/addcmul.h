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
constexpr uint32_t DATA_BLOCK_BYTES = 32;

template <typename T>
class Addcmul {
public:
    __aicore__ inline Addcmul(){};
    __aicore__ inline void Init(GM_ADDR input, GM_ADDR x1, GM_ADDR x2, GM_ADDR y,
                               const AddcmulTilingData* tilingData);
    __aicore__ inline void Process();

private:
    __aicore__ inline void CopyIn(int64_t progress, int64_t currentNum);
    __aicore__ inline void Compute(int64_t currentNum);
    __aicore__ inline void CopyOut(int64_t progress, int64_t currentNum);
    __aicore__ inline void Load(LocalTensor<T>& local, const GlobalTensor<T>& global,
                               int64_t progress, int64_t currentNum);

    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueue;
    TQue<QuePosition::VECIN, BUFFER_NUM> x1Queue;
    TQue<QuePosition::VECIN, BUFFER_NUM> x2Queue;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outputQueue;
    TBuf<QuePosition::VECCALC> floatInput;
    TBuf<QuePosition::VECCALC> floatX1;
    TBuf<QuePosition::VECCALC> floatX2;
    TBuf<QuePosition::VECCALC> scaleBuffer;
    GlobalTensor<T> inputGM;
    GlobalTensor<T> x1GM;
    GlobalTensor<T> x2GM;
    GlobalTensor<T> outputGM;
    int64_t blockLength_ = 0;
    int64_t ubLength_ = 0;
    float value_ = 1.0f;
};

template <typename T>
__aicore__ inline void Addcmul<T>::Init(GM_ADDR input, GM_ADDR x1, GM_ADDR x2, GM_ADDR y,
                                      const AddcmulTilingData* tilingData)
{
    const int64_t offset = static_cast<int64_t>(GetBlockIdx()) * tilingData->blockFactor;
    const int64_t remaining = tilingData->totalNum - offset;
    if (remaining <= 0 || tilingData->ubFactor <= 0) {
        return;
    }
    blockLength_ = remaining < tilingData->blockFactor ? remaining : tilingData->blockFactor;
    ubLength_ = tilingData->ubFactor;
    value_ = tilingData->value;
    inputGM.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(input) + offset, blockLength_);
    x1GM.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x1) + offset, blockLength_);
    x2GM.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x2) + offset, blockLength_);
    outputGM.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(y) + offset, blockLength_);
    pipe.InitBuffer(inputQueue, BUFFER_NUM, ubLength_ * sizeof(T));
    pipe.InitBuffer(x1Queue, BUFFER_NUM, ubLength_ * sizeof(T));
    pipe.InitBuffer(x2Queue, BUFFER_NUM, ubLength_ * sizeof(T));
    pipe.InitBuffer(outputQueue, BUFFER_NUM, ubLength_ * sizeof(T));
    pipe.InitBuffer(scaleBuffer, ubLength_ * sizeof(float));
    if constexpr (sizeof(T) == sizeof(half)) {
        pipe.InitBuffer(floatInput, ubLength_ * sizeof(float));
        pipe.InitBuffer(floatX1, ubLength_ * sizeof(float));
        pipe.InitBuffer(floatX2, ubLength_ * sizeof(float));
    }
}

template <typename T>
__aicore__ inline void Addcmul<T>::Load(LocalTensor<T>& local, const GlobalTensor<T>& global,
                                      int64_t progress, int64_t currentNum)
{
    const uint32_t bytes = currentNum * sizeof(T);
    if (bytes % DATA_BLOCK_BYTES == 0) {
        DataCopy(local, global[progress], static_cast<uint32_t>(currentNum));
    } else {
        const DataCopyExtParams copy{1, bytes, 0, 0, 0};
        const DataCopyPadExtParams<T> pad{false, 0, 0, 0};
        DataCopyPad(local, global[progress], copy, pad);
    }
}

template <typename T>
__aicore__ inline void Addcmul<T>::CopyIn(int64_t progress, int64_t currentNum)
{
    LocalTensor<T> input = inputQueue.AllocTensor<T>();
    LocalTensor<T> x1 = x1Queue.AllocTensor<T>();
    LocalTensor<T> x2 = x2Queue.AllocTensor<T>();
    Load(input, inputGM, progress, currentNum);
    Load(x1, x1GM, progress, currentNum);
    Load(x2, x2GM, progress, currentNum);
    inputQueue.EnQue(input);
    x1Queue.EnQue(x1);
    x2Queue.EnQue(x2);
}

template <typename T>
__aicore__ inline void Addcmul<T>::Compute(int64_t currentNum)
{
    LocalTensor<T> input = inputQueue.DeQue<T>();
    LocalTensor<T> x1 = x1Queue.DeQue<T>();
    LocalTensor<T> x2 = x2Queue.DeQue<T>();
    LocalTensor<T> output = outputQueue.AllocTensor<T>();
    LocalTensor<float> scale = scaleBuffer.Get<float>();
    const int32_t count = static_cast<int32_t>(currentNum);
    Duplicate(scale, value_, count);
    if constexpr (sizeof(T) == sizeof(half)) {
        LocalTensor<float> base = floatInput.Get<float>();
        LocalTensor<float> left = floatX1.Get<float>();
        LocalTensor<float> right = floatX2.Get<float>();
        Cast(base, input, RoundMode::CAST_NONE, count);
        Cast(left, x1, RoundMode::CAST_NONE, count);
        Cast(right, x2, RoundMode::CAST_NONE, count);
        PipeBarrier<PIPE_V>();
        Mul(left, left, right, count);
        PipeBarrier<PIPE_V>();
        Mul(left, left, scale, count);
        PipeBarrier<PIPE_V>();
        Add(left, base, left, count);
        PipeBarrier<PIPE_V>();
        Cast(output, left, RoundMode::CAST_RINT, count);
    } else {
        PipeBarrier<PIPE_V>();
        Mul(output, x1, x2, count);
        PipeBarrier<PIPE_V>();
        Mul(output, output, scale, count);
        PipeBarrier<PIPE_V>();
        Add(output, input, output, count);
    }
    outputQueue.EnQue(output);
    inputQueue.FreeTensor(input);
    x1Queue.FreeTensor(x1);
    x2Queue.FreeTensor(x2);
}

template <typename T>
__aicore__ inline void Addcmul<T>::CopyOut(int64_t progress, int64_t currentNum)
{
    LocalTensor<T> output = outputQueue.DeQue<T>();
    const uint32_t bytes = currentNum * sizeof(T);
    if (bytes % DATA_BLOCK_BYTES == 0) {
        DataCopy(outputGM[progress], output, static_cast<uint32_t>(currentNum));
    } else {
        const DataCopyExtParams copy{1, bytes, 0, 0, 0};
        DataCopyPad(outputGM[progress], output, copy);
    }
    outputQueue.FreeTensor(output);
}

template <typename T>
__aicore__ inline void Addcmul<T>::Process()
{
    for (int64_t offset = 0; offset < blockLength_; offset += ubLength_) {
        const int64_t remaining = blockLength_ - offset;
        const int64_t count = remaining < ubLength_ ? remaining : ubLength_;
        CopyIn(offset, count);
        Compute(count);
        CopyOut(offset, count);
    }
}

} // namespace NsAddcmul
#endif // ADDCMUL_H
