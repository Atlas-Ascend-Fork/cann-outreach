/*!
 * \file sqrt.h
 * \brief Sqrt 算子 kernel 类定义
 */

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
    __aicore__ inline Sqrt(){};

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, const SqrtTilingData* tilingData);
    __aicore__ inline void Process();

private:
    __aicore__ inline void CopyIn(int64_t progress, int64_t currentNum);
    __aicore__ inline void CopyOut(int64_t progress, int64_t currentNum);
    __aicore__ inline void Compute(int64_t currentNum);

private:
    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueueX;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outputQueueY;

    GlobalTensor<T> inputGMX;
    GlobalTensor<T> outputGMY;

    int64_t blockLength_ = 0;
    int64_t ubLength_ = 0;
};


template <typename T>
__aicore__ inline void Sqrt<T>::Init(GM_ADDR x, GM_ADDR y, const SqrtTilingData* tilingData)
{
        if (tilingData->totalNum == 0) {
            this->blockLength_ = 0;
            return;
        }
        const int64_t blockIdx = static_cast<int64_t>(GetBlockIdx());
        const int64_t begin = blockIdx * tilingData->blockFactor;
        int64_t remain = tilingData->totalNum - begin;
        if (remain < 0) {
            remain = 0;
        }
        this->blockLength_ = remain < tilingData->blockFactor ? remain : tilingData->blockFactor;
        this->ubLength_ = tilingData->ubFactor;

        inputGMX.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x) + begin, this->blockLength_);
        outputGMY.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(y) + begin, this->blockLength_);
        pipe.InitBuffer(inputQueueX, BUFFER_NUM, this->ubLength_ * sizeof(T));
        pipe.InitBuffer(outputQueueY, BUFFER_NUM, this->ubLength_ * sizeof(T));
}

template <typename T>
__aicore__ inline void Sqrt<T>::CopyIn(int64_t progress, int64_t currentNum)
{
       LocalTensor<T> xLocal = inputQueueX.AllocTensor<T>();
        DataCopyExtParams params{1, static_cast<uint32_t>(currentNum * sizeof(T)), 0, 0, 0};
        DataCopyPadExtParams<T> padParams{false, 0, 0, 0};
        DataCopyPad(xLocal, inputGMX[progress * this->ubLength_], params, padParams);
        inputQueueX.EnQue(xLocal);
}

template <typename T>
__aicore__ inline void Sqrt<T>::Compute(int64_t currentNum)
{
        LocalTensor<T> xLocal = inputQueueX.DeQue<T>();
        LocalTensor<T> yLocal = outputQueueY.AllocTensor<T>();
        AscendC::Sqrt(yLocal, xLocal, currentNum);
        outputQueueY.EnQue(yLocal);
        inputQueueX.FreeTensor(xLocal);
}

template <typename T>
__aicore__ inline void Sqrt<T>::CopyOut(int64_t progress, int64_t currentNum)
{
        LocalTensor<T> yLocal = outputQueueY.DeQue<T>();
        DataCopyExtParams params{1, static_cast<uint32_t>(currentNum * sizeof(T)), 0, 0, 0};
        DataCopyPad(outputGMY[progress * this->ubLength_], yLocal, params);
        outputQueueY.FreeTensor(yLocal);
}

template <typename T>
__aicore__ inline void Sqrt<T>::Process()
{
        if (this->blockLength_ <= 0) {
            return;
        }
        const int64_t loopCount = (this->blockLength_ + this->ubLength_ - 1) / this->ubLength_;
        for (int64_t i = 0; i < loopCount; ++i) {
            int64_t currentNum = this->blockLength_ - i * this->ubLength_;
            currentNum = currentNum < this->ubLength_ ? currentNum : this->ubLength_;
            CopyIn(i, currentNum);
            Compute(currentNum);
            CopyOut(i, currentNum);
        }
}

} // namespace NsSqrt
#endif // SQRT_H
