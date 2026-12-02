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
    TBuf<TPosition::VECCALC> negBuf_;

    GlobalTensor<T> inputGMX;
    GlobalTensor<T> outputGMY;

    DataCopyExtParams dataCopyParams_;
    DataCopyPadExtParams<T> padParams_;

    T negativeSlope_ = static_cast<T>(0.01f);
    int64_t blockLength_ = 0;
    int64_t ubLength_ = 0;
};

template <typename T>
__aicore__ inline void Leakyrelu<T>::Init(GM_ADDR x, GM_ADDR y, const LeakyreluTilingData* tilingData)
{
    const int64_t coreId = static_cast<int64_t>(GetBlockIdx());
    const int64_t offset = coreId * tilingData->blockFactor;
    blockLength_ = tilingData->totalNum - offset;
    if (blockLength_ > tilingData->blockFactor) {
        blockLength_ = tilingData->blockFactor;
    }
    if (blockLength_ <= 0) {
        blockLength_ = 0;
        return;
    }
    ubLength_ = tilingData->ubFactor;
    if (ubLength_ <= 0) {
        blockLength_ = 0;
        return;
    }
    negativeSlope_ = static_cast<T>(tilingData->negativeSlope);

    inputGMX.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x) + offset, blockLength_);
    outputGMY.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(y) + offset, blockLength_);

    dataCopyParams_.blockCount = 1;
    dataCopyParams_.blockLen = 0;
    dataCopyParams_.srcStride = 0;
    dataCopyParams_.dstStride = 0;
    padParams_.isPad = false;
    padParams_.leftPadding = 0;
    padParams_.rightPadding = 0;

    pipe.InitBuffer(inputQueueX, BUFFER_NUM, ubLength_ * sizeof(T));
    pipe.InitBuffer(outputQueueY, BUFFER_NUM, ubLength_ * sizeof(T));
    pipe.InitBuffer(negBuf_, ubLength_ * sizeof(T));
}

template <typename T>
__aicore__ inline void Leakyrelu<T>::CopyIn(int64_t progress, int64_t currentNum)
{
    dataCopyParams_.blockLen = currentNum * sizeof(T);
    LocalTensor<T> xTmp = inputQueueX.AllocTensor<T>();
    DataCopyPad(xTmp, inputGMX[progress * ubLength_], dataCopyParams_, padParams_);
    inputQueueX.EnQue<T>(xTmp);
}

template <typename T>
__aicore__ inline void Leakyrelu<T>::Compute(int64_t currentNum)
{
    LocalTensor<T> xTmp = inputQueueX.DeQue<T>();
    LocalTensor<T> yTmp = outputQueueY.AllocTensor<T>();
    LocalTensor<T> negTmp = negBuf_.Get<T>();
    const int32_t count = static_cast<int32_t>(currentNum);
    // y = max(x, 0) + α * min(x, 0)：4 条向量指令
    AscendC::Maxs(yTmp, xTmp, static_cast<T>(0), count);
    AscendC::Mins(negTmp, xTmp, static_cast<T>(0), count);
    AscendC::Muls(negTmp, negTmp, negativeSlope_, count);
    AscendC::Add(yTmp, yTmp, negTmp, count);
    inputQueueX.FreeTensor(xTmp);
    outputQueueY.EnQue<T>(yTmp);
}

template <typename T>
__aicore__ inline void Leakyrelu<T>::CopyOut(int64_t progress, int64_t currentNum)
{
    dataCopyParams_.blockLen = currentNum * sizeof(T);
    LocalTensor<T> yTmp = outputQueueY.DeQue<T>();
    DataCopyPad(outputGMY[progress * ubLength_], yTmp, dataCopyParams_);
    outputQueueY.FreeTensor(yTmp);
}

template <typename T>
__aicore__ inline void Leakyrelu<T>::Process()
{
    if (blockLength_ <= 0) {
        return;
    }
    const int64_t totalBlock = (blockLength_ + ubLength_ - 1) / ubLength_;
    for (int64_t progress = 0; progress < totalBlock; ++progress) {
        const int64_t remain = blockLength_ - progress * ubLength_;
        const int64_t currentNum = remain < ubLength_ ? remain : ubLength_;
        CopyIn(progress, currentNum);
        Compute(currentNum);
        CopyOut(progress, currentNum);
    }
}

} // namespace NsLeakyrelu
#endif // LEAKYRELU_H
