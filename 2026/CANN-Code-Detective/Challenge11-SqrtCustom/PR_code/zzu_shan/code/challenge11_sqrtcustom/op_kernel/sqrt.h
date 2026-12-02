#ifndef SQRT_H
#define SQRT_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "sqrt_tiling_data.h"
#include "sqrt_tiling_key.h"

namespace NsSqrt {

using namespace AscendC;

constexpr int32_t BUFFER_NUM = 2;

template <typename T>
class Sqrt {
public:
    __aicore__ inline Sqrt() {}

    __aicore__ inline void Init(
        GM_ADDR x,
        GM_ADDR y,
        const SqrtTilingData* tilingData);

    __aicore__ inline void Process();

private:
    __aicore__ inline void CopyIn(
        int64_t progress,
        int64_t currentNum);

    __aicore__ inline void Compute(
        int64_t currentNum);

    __aicore__ inline void CopyOut(
        int64_t progress,
        int64_t currentNum);

private:
    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueueX;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outputQueueY;

    GlobalTensor<T> inputGMX;
    GlobalTensor<T> outputGMY;

    int64_t totalLength_ = 0;
    int64_t blockOffset_ = 0;
    int64_t blockLength_ = 0;
    int64_t ubLength_ = 0;
};

template <typename T>
__aicore__ inline void Sqrt<T>::Init(
    GM_ADDR x,
    GM_ADDR y,
    const SqrtTilingData* tilingData)
{
    totalLength_ = tilingData->totalNum;
    ubLength_ = tilingData->ubFactor;

    const int64_t blockIdx = GetBlockIdx();

    blockOffset_ = blockIdx * tilingData->blockFactor;

    blockLength_ = (blockOffset_ >= totalLength_)
        ? 0
        : ((totalLength_ - blockOffset_) < tilingData->blockFactor
            ? totalLength_ - blockOffset_
            : tilingData->blockFactor);

    inputGMX.SetGlobalBuffer(
        reinterpret_cast<__gm__ T*>(x) + blockOffset_);

    outputGMY.SetGlobalBuffer(
        reinterpret_cast<__gm__ T*>(y) + blockOffset_);

    pipe.InitBuffer(
        inputQueueX,
        BUFFER_NUM,
        ubLength_ * sizeof(T));

    pipe.InitBuffer(
        outputQueueY,
        BUFFER_NUM,
        ubLength_ * sizeof(T));
}

template <typename T>
__aicore__ inline void Sqrt<T>::CopyIn(
    int64_t progress,
    int64_t currentNum)
{
    LocalTensor<T> xLocal =
        inputQueueX.AllocTensor<T>();

    DataCopy(
        xLocal,
        inputGMX[progress * ubLength_],
        currentNum);

    inputQueueX.EnQue(xLocal);
}

template <typename T>
__aicore__ inline void Sqrt<T>::Compute(
    int64_t currentNum)
{
    LocalTensor<T> xLocal =
        inputQueueX.DeQue<T>();

    LocalTensor<T> yLocal =
        outputQueueY.AllocTensor<T>();

    AscendC::Sqrt(
        yLocal,
        xLocal,
        currentNum);

    outputQueueY.EnQue<T>(yLocal);

    inputQueueX.FreeTensor(xLocal);
}

template <typename T>
__aicore__ inline void Sqrt<T>::CopyOut(
    int64_t progress,
    int64_t currentNum)
{
    LocalTensor<T> yLocal =
        outputQueueY.DeQue<T>();

    DataCopy(
        outputGMY[progress * ubLength_],
        yLocal,
        currentNum);

    outputQueueY.FreeTensor(yLocal);
}

template <typename T>
__aicore__ inline void Sqrt<T>::Process()
{
    if (blockLength_ <= 0 || ubLength_ <= 0) {
        return;
    }

    const int64_t loopCount =
        (blockLength_ + ubLength_ - 1) / ubLength_;

    for (int64_t progress = 0;
         progress < loopCount;
         ++progress) {

        const int64_t offset = progress * ubLength_;

        const int64_t remain =
            blockLength_ - offset;

        const int64_t currentNum =
            (remain < ubLength_) ? remain : ubLength_;

        CopyIn(progress, currentNum);
        Compute(currentNum);
        CopyOut(progress, currentNum);
    }
}

} // namespace NsSqrt

#endif