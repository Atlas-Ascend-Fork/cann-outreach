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

    GlobalTensor<T> inputGM;
    GlobalTensor<T> x1GM;
    GlobalTensor<T> x2GM;
    GlobalTensor<T> outputGM;

    int64_t blockLength_ = 0;
    int64_t ubLength_ = 0;
    float value_ = 0;
};

template <typename T>
__aicore__ inline void Addcmul<T>::Init(GM_ADDR input, GM_ADDR x1, GM_ADDR x2, GM_ADDR y, const AddcmulTilingData* tilingData)
{
    int64_t blockIdx = GetBlockIdx();
    int64_t coreOffset = blockIdx * tilingData->blockFactor;
    int64_t coreNum = tilingData->blockFactor;
    if (coreOffset + coreNum > tilingData->totalNum) {
        coreNum = tilingData->totalNum - coreOffset;
    }
    if (coreNum < 0) {
        coreNum = 0;
    }
    blockLength_ = coreNum;
    ubLength_ = tilingData->ubFactor;
    value_ = tilingData->value;

    if (coreNum > 0) {
        inputGM.SetGlobalBuffer((__gm__ T*)input + coreOffset, static_cast<uint64_t>(coreNum));
        x1GM.SetGlobalBuffer((__gm__ T*)x1 + coreOffset, static_cast<uint64_t>(coreNum));
        x2GM.SetGlobalBuffer((__gm__ T*)x2 + coreOffset, static_cast<uint64_t>(coreNum));
        outputGM.SetGlobalBuffer((__gm__ T*)y + coreOffset, static_cast<uint64_t>(coreNum));

        pipe.InitBuffer(inputQueue, BUFFER_NUM, static_cast<uint32_t>(ubLength_ * sizeof(T)));
        pipe.InitBuffer(x1Queue, BUFFER_NUM, static_cast<uint32_t>(ubLength_ * sizeof(T)));
        pipe.InitBuffer(x2Queue, BUFFER_NUM, static_cast<uint32_t>(ubLength_ * sizeof(T)));
        pipe.InitBuffer(outputQueue, BUFFER_NUM, static_cast<uint32_t>(ubLength_ * sizeof(T)));
    }
}

template <typename T>
__aicore__ inline void Addcmul<T>::CopyIn(int64_t progress, int64_t currentNum)
{
    LocalTensor<T> inputLocal = inputQueue.AllocTensor<T>();
    LocalTensor<T> x1Local = x1Queue.AllocTensor<T>();
    LocalTensor<T> x2Local = x2Queue.AllocTensor<T>();

    uint64_t offset = static_cast<uint64_t>(progress * ubLength_);
    uint32_t count = static_cast<uint32_t>(currentNum);
    int64_t alignElements = 32 / sizeof(T);

    if (currentNum % alignElements == 0) {
        DataCopy(inputLocal, inputGM[offset], count);
        DataCopy(x1Local, x1GM[offset], count);
        DataCopy(x2Local, x2GM[offset], count);
    } else {
        uint32_t blockLen = static_cast<uint32_t>(currentNum * sizeof(T));
        DataCopyExtParams copyParams(1, blockLen, 0, 0, 0);
        DataCopyPadExtParams<T> padParams;
        DataCopyPad(inputLocal, inputGM[offset], copyParams, padParams);
        DataCopyPad(x1Local, x1GM[offset], copyParams, padParams);
        DataCopyPad(x2Local, x2GM[offset], copyParams, padParams);
    }

    inputQueue.EnQue(inputLocal);
    x1Queue.EnQue(x1Local);
    x2Queue.EnQue(x2Local);
}

template <typename T>
__aicore__ inline void Addcmul<T>::Compute(int64_t currentNum)
{
    LocalTensor<T> inputLocal = inputQueue.DeQue<T>();
    LocalTensor<T> x1Local = x1Queue.DeQue<T>();
    LocalTensor<T> x2Local = x2Queue.DeQue<T>();
    LocalTensor<T> yLocal = outputQueue.AllocTensor<T>();

    int32_t count = static_cast<int32_t>(currentNum);

    if constexpr (std::is_same_v<T, half>) {
        // float16 路径：用 float32 中间计算保证精度
        TBuf<QuePosition::VECCALC> workBuf1;
        TBuf<QuePosition::VECCALC> workBuf2;
        TBuf<QuePosition::VECCALC> workBuf3;
        pipe.InitBuffer(workBuf1, static_cast<uint32_t>(ubLength_ * sizeof(float)));
        pipe.InitBuffer(workBuf2, static_cast<uint32_t>(ubLength_ * sizeof(float)));
        pipe.InitBuffer(workBuf3, static_cast<uint32_t>(ubLength_ * sizeof(float)));

        LocalTensor<float> inputF32 = workBuf1.Get<float>();
        LocalTensor<float> x1F32 = workBuf2.Get<float>();
        LocalTensor<float> x2F32 = workBuf3.Get<float>();

        Cast(inputF32, inputLocal, RoundMode::CAST_NONE, count);
        Cast(x1F32, x1Local, RoundMode::CAST_NONE, count);
        Cast(x2F32, x2Local, RoundMode::CAST_NONE, count);

        // y = input + value * x1 * x2 (in float32)
        Mul(x1F32, x1F32, x2F32, count);
        Muls(x1F32, x1F32, value_, count);
        Add(inputF32, inputF32, x1F32, count);

        Cast(yLocal, inputF32, RoundMode::CAST_RINT, count);
    } else {
        // float32 路径：直接计算
        Mul(x1Local, x1Local, x2Local, count);
        Muls(x1Local, x1Local, value_, count);
        Add(yLocal, inputLocal, x1Local, count);
    }

    outputQueue.EnQue(yLocal);
    inputQueue.FreeTensor(inputLocal);
    x1Queue.FreeTensor(x1Local);
    x2Queue.FreeTensor(x2Local);
}

template <typename T>
__aicore__ inline void Addcmul<T>::CopyOut(int64_t progress, int64_t currentNum)
{
    LocalTensor<T> yLocal = outputQueue.DeQue<T>();

    uint64_t offset = static_cast<uint64_t>(progress * ubLength_);
    uint32_t count = static_cast<uint32_t>(currentNum);
    int64_t alignElements = 32 / sizeof(T);

    if (currentNum % alignElements == 0) {
        DataCopy(outputGM[offset], yLocal, count);
    } else {
        uint32_t blockLen = static_cast<uint32_t>(currentNum * sizeof(T));
        DataCopyExtParams copyParams(1, blockLen, 0, 0, 0);
        DataCopyPad(outputGM[offset], yLocal, copyParams);
    }

    outputQueue.FreeTensor(yLocal);
}

template <typename T>
__aicore__ inline void Addcmul<T>::Process()
{
    if (blockLength_ <= 0) {
        return;
    }
    int64_t loopCount = (blockLength_ + ubLength_ - 1) / ubLength_;
    for (int64_t i = 0; i < loopCount; i++) {
        int64_t currentNum = ubLength_;
        if (i * ubLength_ + ubLength_ > blockLength_) {
            currentNum = blockLength_ - i * ubLength_;
        }
        CopyIn(i, currentNum);
        Compute(currentNum);
        CopyOut(i, currentNum);
    }
}

} // namespace NsAddcmul
#endif // ADDCMUL_H
