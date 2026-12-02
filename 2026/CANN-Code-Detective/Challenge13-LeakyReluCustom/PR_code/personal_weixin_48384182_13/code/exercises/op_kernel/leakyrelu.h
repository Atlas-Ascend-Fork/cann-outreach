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

constexpr int32_t BUFFER_NUM = 2;
constexpr float DEFAULT_NEGATIVE_SLOPE = 0.01f;

template <typename T>
class Leakyrelu {
public:
    __aicore__ inline Leakyrelu(){};

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, const LeakyreluTilingData* tilingData);
    __aicore__ inline void Process();

private:
    __aicore__ inline void CopyIn(int64_t progress, int64_t currentNum);
    __aicore__ inline void CopyOut(int64_t progress, int64_t currentNum);
    __aicore__ inline void Compute(int64_t currentNum);

private:
    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueueX;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outputQueueY;
    TBuf<TPosition::VECCALC> tmpBufPos;
    TBuf<TPosition::VECCALC> tmpBufNeg;

    GlobalTensor<T> inputGMX;
    GlobalTensor<T> outputGMY;

    int64_t blockLength_ = 0;
    int64_t ubLength_ = 0;
    float negativeSlope_ = DEFAULT_NEGATIVE_SLOPE;
};

template <typename T>
__aicore__ inline void Leakyrelu<T>::Init(GM_ADDR x, GM_ADDR y, const LeakyreluTilingData* tilingData)
{
    blockLength_ = tilingData->blockFactor;
    ubLength_ = tilingData->ubFactor;
    negativeSlope_ = tilingData->negativeSlope;

    int64_t offset = static_cast<int64_t>(GetBlockIdx()) * blockLength_;
    int64_t remain = tilingData->totalNum - offset;
    if (remain < 0) {
        remain = 0;
    }
    if (remain < blockLength_) {
        blockLength_ = remain;
    }

    inputGMX.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x) + offset, blockLength_);
    outputGMY.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(y) + offset, blockLength_);

    pipe.InitBuffer(inputQueueX, BUFFER_NUM, static_cast<uint32_t>(ubLength_ * sizeof(T)));
    pipe.InitBuffer(outputQueueY, BUFFER_NUM, static_cast<uint32_t>(ubLength_ * sizeof(T)));
    pipe.InitBuffer(tmpBufPos, static_cast<uint32_t>(ubLength_ * sizeof(float)));
    pipe.InitBuffer(tmpBufNeg, static_cast<uint32_t>(ubLength_ * sizeof(float)));
}

template <typename T>
__aicore__ inline void Leakyrelu<T>::CopyIn(int64_t progress, int64_t currentNum)
{
    LocalTensor<T> xLocal = inputQueueX.AllocTensor<T>();
    DataCopyExtParams copyParams{1, static_cast<uint32_t>(currentNum * sizeof(T)), 0, 0, 0};
    DataCopyPadExtParams<T> padParams{false, 0, 0, 0};
    DataCopyPad(xLocal, inputGMX[progress * ubLength_], copyParams, padParams);
    inputQueueX.EnQue(xLocal);
}

template <typename T>
__aicore__ inline void Leakyrelu<T>::Compute(int64_t currentNum)
{
    LocalTensor<T> xLocal = inputQueueX.DeQue<T>();
    LocalTensor<T> yLocal = outputQueueY.AllocTensor<T>();

    if constexpr (sizeof(T) == sizeof(float)) {
        LocalTensor<float> posLocal = tmpBufPos.Get<float>();
        LocalTensor<float> negLocal = tmpBufNeg.Get<float>();
        Maxs(posLocal, xLocal, 0.0f, currentNum);
        Mins(negLocal, xLocal, 0.0f, currentNum);
        Muls(negLocal, negLocal, negativeSlope_, currentNum);
        Add(yLocal, posLocal, negLocal, currentNum);
    } else {
        LocalTensor<float> fxLocal = tmpBufPos.Get<float>();
        LocalTensor<float> fnegLocal = tmpBufNeg.Get<float>();
        Cast(fxLocal, xLocal, RoundMode::CAST_NONE, currentNum);
        Mins(fnegLocal, fxLocal, 0.0f, currentNum);
        Muls(fnegLocal, fnegLocal, negativeSlope_, currentNum);
        Maxs(fxLocal, fxLocal, 0.0f, currentNum);
        Add(fxLocal, fxLocal, fnegLocal, currentNum);
        Cast(yLocal, fxLocal, RoundMode::CAST_RINT, currentNum);
    }

    inputQueueX.FreeTensor(xLocal);
    outputQueueY.EnQue(yLocal);
}

template <typename T>
__aicore__ inline void Leakyrelu<T>::CopyOut(int64_t progress, int64_t currentNum)
{
    LocalTensor<T> yLocal = outputQueueY.DeQue<T>();
    DataCopyExtParams copyParams{1, static_cast<uint32_t>(currentNum * sizeof(T)), 0, 0, 0};
    DataCopyPad(outputGMY[progress * ubLength_], yLocal, copyParams);
    outputQueueY.FreeTensor(yLocal);
}

template <typename T>
__aicore__ inline void Leakyrelu<T>::Process()
{
    if (blockLength_ <= 0 || ubLength_ <= 0) {
        return;
    }
    int64_t ubLoopCount = (blockLength_ + ubLength_ - 1) / ubLength_;
    for (int64_t i = 0; i < ubLoopCount; i++) {
        int64_t currentNum = blockLength_ - i * ubLength_;
        if (currentNum > ubLength_) {
            currentNum = ubLength_;
        }
        CopyIn(i, currentNum);
        Compute(currentNum);
        CopyOut(i, currentNum);
    }
}

} // namespace NsLeakyrelu
#endif // LEAKYRELU_H