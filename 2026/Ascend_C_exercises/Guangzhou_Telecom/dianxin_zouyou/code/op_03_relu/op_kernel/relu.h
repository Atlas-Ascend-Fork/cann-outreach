/*!
 * \file relu.h
 * \brief Relu 算子 kernel 类定义
 */

#ifndef RELU_H
#define RELU_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "relu_tiling_data.h"
#include "relu_tiling_key.h"

namespace NsRelu {

using namespace AscendC;

constexpr int32_t BUFFER_NUM = 2;

template <typename T>
class Relu {
public:
    __aicore__ inline Relu(){};

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, const ReluTilingData* tilingData);
    __aicore__ inline void Process();

private:
    __aicore__ inline void CopyIn(int64_t gmOffset, int64_t currentNum);
    __aicore__ inline void CopyOut(int64_t gmOffset, int64_t currentNum);
    __aicore__ inline void Compute(int64_t currentNum);

private:
    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueueX;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outputQueueY;

    GlobalTensor<T> inputGMX;
    GlobalTensor<T> outputGMY;

    const ReluTilingData* tilingDataPtr_ = nullptr;
    int64_t coreStart_ = 0;       // 本核在整张量中的起始元素下标
    int64_t coreLength_ = 0;      // 本核实际负责的元素个数
};

template <typename T>
__aicore__ inline void Relu<T>::Init(GM_ADDR x, GM_ADDR y, const ReluTilingData* tilingData)
{
    tilingDataPtr_ = tilingData;

    int64_t blockIdx = static_cast<int64_t>(GetBlockIdx());
    coreStart_ = blockIdx * tilingData->blockFactor;
    if (coreStart_ >= tilingData->totalNum) {
        coreLength_ = 0;
        return;
    }
    coreLength_ = tilingData->totalNum - coreStart_;
    if (coreLength_ > tilingData->blockFactor) {
        coreLength_ = tilingData->blockFactor;
    }

    inputGMX.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x) + coreStart_,
                             static_cast<uint64_t>(coreLength_));
    outputGMY.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(y) + coreStart_,
                              static_cast<uint64_t>(coreLength_));

    // ubFactor 是元素个数，乘 sizeof(T) 得到字节数
    uint32_t ubBytes = static_cast<uint32_t>(tilingData->ubFactor * sizeof(T));
    pipe.InitBuffer(inputQueueX, BUFFER_NUM, ubBytes);
    pipe.InitBuffer(outputQueueY, BUFFER_NUM, ubBytes);
}

template <typename T>
__aicore__ inline void Relu<T>::CopyIn(int64_t gmOffset, int64_t currentNum)
{
    LocalTensor<T> xLocal = inputQueueX.AllocTensor<T>();
    DataCopy(xLocal, inputGMX[gmOffset], static_cast<uint32_t>(currentNum));
    inputQueueX.EnQue(xLocal);
}

template <typename T>
__aicore__ inline void Relu<T>::Compute(int64_t currentNum)
{
    LocalTensor<T> xLocal = inputQueueX.DeQue<T>();
    LocalTensor<T> yLocal = outputQueueY.AllocTensor<T>();

    // y = max(x, 0)
    AscendC::Maxs(yLocal, xLocal, static_cast<T>(0), static_cast<int32_t>(currentNum));

    outputQueueY.EnQue(yLocal);
    inputQueueX.FreeTensor(xLocal);
}

template <typename T>
__aicore__ inline void Relu<T>::CopyOut(int64_t gmOffset, int64_t currentNum)
{
    LocalTensor<T> yLocal = outputQueueY.DeQue<T>();
    DataCopy(outputGMY[gmOffset], yLocal, static_cast<uint32_t>(currentNum));
    outputQueueY.FreeTensor(yLocal);
}

template <typename T>
__aicore__ inline void Relu<T>::Process()
{
    if (coreLength_ <= 0) {
        return;
    }

    int64_t ubFactor = tilingDataPtr_->ubFactor;
    for (int64_t offset = 0; offset < coreLength_; offset += ubFactor) {
        int64_t currentNum = coreLength_ - offset;
        if (currentNum > ubFactor) {
            currentNum = ubFactor;
        }
        CopyIn(offset, currentNum);
        Compute(currentNum);
        CopyOut(offset, currentNum);
    }
}

} // namespace NsRelu
#endif // RELU_H