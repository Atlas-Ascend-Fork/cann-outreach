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
    TBuf<QuePosition::VECCALC> buf1, buf2;

    GlobalTensor<T> inputGMX;
    GlobalTensor<T> outputGMY;

    int64_t coreLength_ = 0;  // 本核需要处理的元素数量（大核为 formerLength，尾核为 tailLength）
    int64_t ubFactor_ = 0;    // 每次 UB 迭代处理的元素数量
};

template <typename T>
__aicore__ inline void Sqrt<T>::Init(GM_ADDR x, GM_ADDR y, const SqrtTilingData* tilingData)
{
    int64_t blockIdx = GetBlockIdx();
    // 大小核：前 formerNum 个核满载 formerLength，最后一个核处理 tailLength 个尾块
    int64_t coreLength =
        (blockIdx < tilingData->formerNum) ? tilingData->formerLength : tilingData->tailLength;
    int64_t coreOffset = blockIdx * tilingData->formerLength;
    inputGMX.SetGlobalBuffer((__gm__ T*)x + coreOffset, coreLength);
    outputGMY.SetGlobalBuffer((__gm__ T*)y + coreOffset, coreLength);
    coreLength_ = coreLength;
    ubFactor_ = tilingData->ubFactor;

    pipe.InitBuffer(inputQueueX, BUFFER_NUM, ubFactor_ * sizeof(T));
    pipe.InitBuffer(outputQueueY, BUFFER_NUM, ubFactor_ * sizeof(T));
    if constexpr (std::is_same_v<T, half>) {
        pipe.InitBuffer(buf1, ubFactor_ * sizeof(float));
        pipe.InitBuffer(buf2, ubFactor_ * sizeof(float));
    }
}

template <typename T>
__aicore__ inline void Sqrt<T>::CopyIn(int64_t progress, int64_t currentNum)
{
    LocalTensor<T> xLocal = inputQueueX.AllocTensor<T>();
    DataCopy(xLocal, inputGMX[progress * ubFactor_], currentNum);
    inputQueueX.EnQue(xLocal);
}

template <typename T>
__aicore__ inline void Sqrt<T>::Compute(int64_t currentNum)
{
    LocalTensor<T> xLocal = inputQueueX.DeQue<T>();
    LocalTensor<T> yLocal = outputQueueY.AllocTensor<T>();
    if constexpr (std::is_same_v<T, float>) {
        AscendC::Sqrt(yLocal, xLocal, currentNum);
    } else { // half branch
        LocalTensor<float> tmpLocal1 = buf1.Get<float>();
        LocalTensor<float> tmpLocal2 = buf2.Get<float>();
        Cast(tmpLocal1, xLocal, AscendC::RoundMode::CAST_NONE, currentNum);
        AscendC::Sqrt(tmpLocal2, tmpLocal1, currentNum);
        Cast(yLocal, tmpLocal2, AscendC::RoundMode::CAST_RINT, currentNum);
    }
    inputQueueX.FreeTensor(xLocal);
    outputQueueY.EnQue(yLocal);
}

template <typename T>
__aicore__ inline void Sqrt<T>::CopyOut(int64_t progress, int64_t currentNum)
{
    LocalTensor<T> yLocal = outputQueueY.DeQue<T>();
    DataCopy(outputGMY[progress * ubFactor_], yLocal, currentNum);
    outputQueueY.FreeTensor(yLocal);
}

template <typename T>
__aicore__ inline void Sqrt<T>::Process()
{
    if (coreLength_ <= 0 || ubFactor_ <= 0) {
        return;
    }
    int64_t roundNum = (coreLength_ + ubFactor_ - 1) / ubFactor_;
    for (int64_t i = 0; i < roundNum; i++) {
        int64_t remaining = coreLength_ - i * ubFactor_;
        int64_t currentNum = (remaining > ubFactor_) ? ubFactor_ : remaining;
        CopyIn(i, currentNum);
        Compute(currentNum);
        CopyOut(i, currentNum);
    }
}

} // namespace NsSqrt
#endif // SQRT_H
