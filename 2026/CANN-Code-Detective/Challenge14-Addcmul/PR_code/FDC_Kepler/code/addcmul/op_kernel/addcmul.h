/*!
 * \file addcmul.h
 * \brief Addcmul operator kernel implementation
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

    // float buffers used when T is half, to keep compute precision
    TBuf<TPosition::VECCALC> castBufIn;
    TBuf<TPosition::VECCALC> castBufX1;
    TBuf<TPosition::VECCALC> castBufX2;
    TBuf<TPosition::VECCALC> castBufY;

    GlobalTensor<T> inputGMIn;
    GlobalTensor<T> inputGMX1;
    GlobalTensor<T> inputGMX2;
    GlobalTensor<T> outputGMY;

    int64_t blockLength_ = 0;
    int64_t ubLength_ = 0;
    float value_ = 1.0f;
};

template <typename T>
__aicore__ inline void Addcmul<T>::Init(GM_ADDR input, GM_ADDR x1, GM_ADDR x2, GM_ADDR y,
                                        const AddcmulTilingData* tilingData)
{
    const int64_t totalNum = tilingData->totalNum;
    const int64_t blockFactor = tilingData->blockFactor;
    const int64_t blockStart = static_cast<int64_t>(GetBlockIdx()) * blockFactor;

    // Each block handles its own slice of the input.
    blockLength_ = totalNum - blockStart;
    if (blockLength_ < 0) {
        blockLength_ = 0;
    } else if (blockLength_ > blockFactor) {
        blockLength_ = blockFactor;
    }
    ubLength_ = tilingData->ubFactor;
    value_ = tilingData->value;

    inputGMIn.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(input) + blockStart, blockLength_);
    inputGMX1.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x1) + blockStart, blockLength_);
    inputGMX2.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x2) + blockStart, blockLength_);
    outputGMY.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(y) + blockStart, blockLength_);

    pipe.InitBuffer(inputQueueIn, BUFFER_NUM, ubLength_ * static_cast<int64_t>(sizeof(T)));
    pipe.InitBuffer(inputQueueX1, BUFFER_NUM, ubLength_ * static_cast<int64_t>(sizeof(T)));
    pipe.InitBuffer(inputQueueX2, BUFFER_NUM, ubLength_ * static_cast<int64_t>(sizeof(T)));
    pipe.InitBuffer(outputQueueY, BUFFER_NUM, ubLength_ * static_cast<int64_t>(sizeof(T)));
    if constexpr (sizeof(T) == 2) {
        pipe.InitBuffer(castBufIn, ubLength_ * static_cast<int64_t>(sizeof(float)));
        pipe.InitBuffer(castBufX1, ubLength_ * static_cast<int64_t>(sizeof(float)));
        pipe.InitBuffer(castBufX2, ubLength_ * static_cast<int64_t>(sizeof(float)));
        pipe.InitBuffer(castBufY, ubLength_ * static_cast<int64_t>(sizeof(float)));
    }
}

template <typename T>
__aicore__ inline void Addcmul<T>::CopyIn(int64_t progress, int64_t currentNum)
{
    LocalTensor<T> inLocal = inputQueueIn.AllocTensor<T>();
    LocalTensor<T> x1Local = inputQueueX1.AllocTensor<T>();
    LocalTensor<T> x2Local = inputQueueX2.AllocTensor<T>();

    // The tail block may not be 32Byte aligned, so use DataCopyPad.
    DataCopyExtParams copyParams{1, static_cast<uint32_t>(currentNum * static_cast<int64_t>(sizeof(T))), 0, 0, 0};
    DataCopyPadExtParams<T> padParams{false, 0, 0, 0};
    DataCopyPad(inLocal, inputGMIn[static_cast<uint32_t>(progress)], copyParams, padParams);
    DataCopyPad(x1Local, inputGMX1[static_cast<uint32_t>(progress)], copyParams, padParams);
    DataCopyPad(x2Local, inputGMX2[static_cast<uint32_t>(progress)], copyParams, padParams);

    inputQueueIn.EnQue(inLocal);
    inputQueueX1.EnQue(x1Local);
    inputQueueX2.EnQue(x2Local);
}

template <typename T>
__aicore__ inline void Addcmul<T>::Compute(int64_t currentNum)
{
    LocalTensor<T> inLocal = inputQueueIn.DeQue<T>();
    LocalTensor<T> x1Local = inputQueueX1.DeQue<T>();
    LocalTensor<T> x2Local = inputQueueX2.DeQue<T>();
    LocalTensor<T> yLocal = outputQueueY.AllocTensor<T>();

    const uint32_t calCount = static_cast<uint32_t>(currentNum);

    if constexpr (sizeof(T) == 2) {
        // Compute in float32 for better precision when the input is half.
        LocalTensor<float> fIn = castBufIn.Get<float>();
        LocalTensor<float> fX1 = castBufX1.Get<float>();
        LocalTensor<float> fX2 = castBufX2.Get<float>();
        LocalTensor<float> fY = castBufY.Get<float>();

        Cast(fIn, inLocal, RoundMode::CAST_NONE, calCount);
        Cast(fX1, x1Local, RoundMode::CAST_NONE, calCount);
        Cast(fX2, x2Local, RoundMode::CAST_NONE, calCount);

        Muls(fY, fX1, value_, calCount);
        Mul(fY, fY, fX2, calCount);
        Add(fY, fY, fIn, calCount);

        Cast(yLocal, fY, RoundMode::CAST_RINT, calCount);
    } else {
        // y = input + value * x1 * x2
        Muls(yLocal, x1Local, value_, calCount);
        Mul(yLocal, yLocal, x2Local, calCount);
        Add(yLocal, yLocal, inLocal, calCount);
    }

    outputQueueY.EnQue<T>(yLocal);
    inputQueueIn.FreeTensor(inLocal);
    inputQueueX1.FreeTensor(x1Local);
    inputQueueX2.FreeTensor(x2Local);
}

template <typename T>
__aicore__ inline void Addcmul<T>::CopyOut(int64_t progress, int64_t currentNum)
{
    LocalTensor<T> yLocal = outputQueueY.DeQue<T>();

    DataCopyExtParams copyParams{1, static_cast<uint32_t>(currentNum * static_cast<int64_t>(sizeof(T))), 0, 0, 0};
    DataCopyPad(outputGMY[static_cast<uint32_t>(progress)], yLocal, copyParams);

    outputQueueY.FreeTensor(yLocal);
}

template <typename T>
__aicore__ inline void Addcmul<T>::Process()
{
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

} // namespace NsAddcmul
#endif // ADDCMUL_H