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
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueueIn;
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueueX1;
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueueX2;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outputQueueY;
    TBuf<TPosition::VECCALC> castBufX1;
    TBuf<TPosition::VECCALC> castBufX2;

    GlobalTensor<T> inputGM;
    GlobalTensor<T> x1GM;
    GlobalTensor<T> x2GM;
    GlobalTensor<T> outputGMY;

    int64_t blockLength_ = 0;
    int64_t ubLength_ = 0;
    float value_ = 1.0f;
};

// TODO: 实现具体的 kernel 逻辑
template <typename T>
__aicore__ inline void Addcmul<T>::Init(GM_ADDR input, GM_ADDR x1, GM_ADDR x2, GM_ADDR y, const AddcmulTilingData* tilingData)
{
    // TODO: 实现 Init 逻辑
    const int64_t blockIdx = GetBlockIdx();
    const int64_t offset = blockIdx * tilingData->blockFactor;
    blockLength_ = tilingData->totalNum - offset;
    if (blockLength_ < 0) {
        blockLength_ = 0;
    }
    if (blockLength_ > tilingData->blockFactor) {
        blockLength_ = tilingData->blockFactor;
    }

    ubLength_ = tilingData->ubFactor;
    if (ubLength_ <= 0) {
        ubLength_ = 1;
    }
    if (blockLength_ > 0 && ubLength_ > blockLength_) {
        ubLength_ = blockLength_;
    }
    value_ = tilingData->value;

    if (blockLength_ > 0) {
        inputGM.SetGlobalBuffer((__gm__ T*)input + offset, blockLength_);
        x1GM.SetGlobalBuffer((__gm__ T*)x1 + offset, blockLength_);
        x2GM.SetGlobalBuffer((__gm__ T*)x2 + offset, blockLength_);
        outputGMY.SetGlobalBuffer((__gm__ T*)y + offset, blockLength_);
    }

    constexpr int64_t alignElem = 32 / sizeof(T);
    const int64_t bufferElemNum = (ubLength_ + alignElem - 1) / alignElem * alignElem;
    const uint32_t bufferByteSize = static_cast<uint32_t>(bufferElemNum * sizeof(T));

    pipe.InitBuffer(inputQueueIn, BUFFER_NUM, bufferByteSize);
    pipe.InitBuffer(inputQueueX1, BUFFER_NUM, bufferByteSize);
    pipe.InitBuffer(inputQueueX2, BUFFER_NUM, bufferByteSize);
    pipe.InitBuffer(outputQueueY, BUFFER_NUM, bufferByteSize);
    if constexpr (sizeof(T) == sizeof(half)) {
        const uint32_t castByteSize = static_cast<uint32_t>(bufferElemNum * sizeof(float));
        pipe.InitBuffer(castBufX1, castByteSize);
        pipe.InitBuffer(castBufX2, castByteSize);
    }
}

template <typename T>
__aicore__ inline void Addcmul<T>::CopyIn(int64_t progress, int64_t currentNum)
{
    // TODO: 实现 CopyIn 逻辑
    LocalTensor<T> inputLocal = inputQueueIn.AllocTensor<T>();
    DataCopy(inputLocal, inputGM[progress], currentNum);
    inputQueueIn.EnQue(inputLocal);

    LocalTensor<T> x1Local = inputQueueX1.AllocTensor<T>();
    DataCopy(x1Local, x1GM[progress], currentNum);
    inputQueueX1.EnQue(x1Local);

    LocalTensor<T> x2Local = inputQueueX2.AllocTensor<T>();
    DataCopy(x2Local, x2GM[progress], currentNum);
    inputQueueX2.EnQue(x2Local);
}

template <typename T>
__aicore__ inline void Addcmul<T>::Compute(int64_t currentNum)
{
    // TODO: 实现 Compute 逻辑
    LocalTensor<T> inputLocal = inputQueueIn.DeQue<T>();
    LocalTensor<T> x1Local = inputQueueX1.DeQue<T>();
    LocalTensor<T> x2Local = inputQueueX2.DeQue<T>();
    LocalTensor<T> yLocal = outputQueueY.AllocTensor<T>();

    if constexpr (sizeof(T) == sizeof(half)) {
        LocalTensor<float> x1Float = castBufX1.Get<float>();
        LocalTensor<float> tmpFloat = castBufX2.Get<float>();
        Cast(x1Float, x1Local, RoundMode::CAST_NONE, currentNum);
        Cast(tmpFloat, x2Local, RoundMode::CAST_NONE, currentNum);
        Muls(x1Float, x1Float, value_, currentNum);
        Mul(x1Float, x1Float, tmpFloat, currentNum);
        Cast(tmpFloat, inputLocal, RoundMode::CAST_NONE, currentNum);
        Add(x1Float, x1Float, tmpFloat, currentNum);
        Cast(yLocal, x1Float, RoundMode::CAST_RINT, currentNum);
    } else {
        Muls(x1Local, x1Local, value_, currentNum);
        Mul(x1Local, x1Local, x2Local, currentNum);
        Add(yLocal, inputLocal, x1Local, currentNum);
    }

    outputQueueY.EnQue(yLocal);

    inputQueueIn.FreeTensor(inputLocal);
    inputQueueX1.FreeTensor(x1Local);
    inputQueueX2.FreeTensor(x2Local);
}

template <typename T>
__aicore__ inline void Addcmul<T>::CopyOut(int64_t progress, int64_t currentNum)
{
    // TODO: 实现 CopyOut 逻辑
    LocalTensor<T> yLocal = outputQueueY.DeQue<T>();
    DataCopy(outputGMY[progress], yLocal, currentNum);
    outputQueueY.FreeTensor(yLocal);
}

template <typename T>
__aicore__ inline void Addcmul<T>::Process()
{
    // TODO: 实现 Process 逻辑
    const int64_t loopCount = (blockLength_ + ubLength_ - 1) / ubLength_;
    for (int64_t i = 0; i < loopCount; ++i) {
        const int64_t progress = i * ubLength_;
        int64_t currentNum = blockLength_ - progress;
        if (currentNum > ubLength_) {
            currentNum = ubLength_;
        }
        CopyIn(progress, currentNum);
        Compute(currentNum);
        CopyOut(progress, currentNum);
    }
}

} // namespace NsAddcmul
#endif // ADDCMUL_H