/*!
 * \file addcmul.h
 * \brief Addcmul 算子 kernel 类定义
 */

#ifndef ADDCMUL_H
#define ADDCMUL_H

#include <type_traits>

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
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueueX;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outputQueueY;

    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueueX1;
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueueX2;
    TBuf<QuePosition::VECCALC> workA;
    TBuf<QuePosition::VECCALC> workB;
    GlobalTensor<T> inputGMX;
    GlobalTensor<T> inputGMX1;
    GlobalTensor<T> inputGMX2;
    GlobalTensor<T> outputGMY;

    int64_t blockLength_ = 0;
    int64_t ubLength_ = 1;
    float value_ = 1.0F;
};

template <typename T>
__aicore__ inline void Addcmul<T>::Init(GM_ADDR input, GM_ADDR x1, GM_ADDR x2, GM_ADDR y, const AddcmulTilingData* tilingData)
{
    const int64_t offset = static_cast<int64_t>(GetBlockIdx()) * tilingData->blockFactor;
    const int64_t remaining = tilingData->totalNum - offset;
    blockLength_ = remaining < tilingData->blockFactor ? remaining : tilingData->blockFactor;
    if (blockLength_ <= 0 || tilingData->ubFactor <= 0) {
        blockLength_ = 0;
        return;
    }
    ubLength_ = tilingData->ubFactor;
    value_ = tilingData->value;
    inputGMX.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(input) + offset, blockLength_);
    inputGMX1.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x1) + offset, blockLength_);
    inputGMX2.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x2) + offset, blockLength_);
    outputGMY.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(y) + offset, blockLength_);
    pipe.InitBuffer(inputQueueX, BUFFER_NUM, ubLength_ * sizeof(T));
    pipe.InitBuffer(inputQueueX1, BUFFER_NUM, ubLength_ * sizeof(T));
    pipe.InitBuffer(inputQueueX2, BUFFER_NUM, ubLength_ * sizeof(T));
    pipe.InitBuffer(outputQueueY, BUFFER_NUM, ubLength_ * sizeof(T));
    if constexpr (std::is_same_v<T, half>) {
        pipe.InitBuffer(workA, ubLength_ * sizeof(float));
        pipe.InitBuffer(workB, ubLength_ * sizeof(float));
    }
}

template <typename T>
__aicore__ inline void Addcmul<T>::CopyIn(int64_t progress, int64_t currentNum)
{
    auto input = inputQueueX.template AllocTensor<T>();
    auto x1 = inputQueueX1.template AllocTensor<T>();
    auto x2 = inputQueueX2.template AllocTensor<T>();
    DataCopy(input, inputGMX[progress], currentNum);
    DataCopy(x1, inputGMX1[progress], currentNum);
    DataCopy(x2, inputGMX2[progress], currentNum);
    inputQueueX.EnQue(input);
    inputQueueX1.EnQue(x1);
    inputQueueX2.EnQue(x2);
}

template <typename T>
__aicore__ inline void Addcmul<T>::Compute(int64_t currentNum)
{
    auto input = inputQueueX.template DeQue<T>();
    auto x1 = inputQueueX1.template DeQue<T>();
    auto x2 = inputQueueX2.template DeQue<T>();
    auto y = outputQueueY.template AllocTensor<T>();
    if constexpr (std::is_same_v<T, half>) {
        auto a = workA.Get<float>();
        auto b = workB.Get<float>();
        Cast(a, x1, RoundMode::CAST_NONE, currentNum);
        Cast(b, x2, RoundMode::CAST_NONE, currentNum);
        PipeBarrier<PIPE_V>();
        Mul(a, a, b, currentNum);
        PipeBarrier<PIPE_V>();
        Muls(a, a, value_, currentNum);
        Cast(b, input, RoundMode::CAST_NONE, currentNum);
        PipeBarrier<PIPE_V>();
        Add(a, a, b, currentNum);
        PipeBarrier<PIPE_V>();
        Cast(y, a, RoundMode::CAST_RINT, currentNum);
    } else {
        Mul(y, x1, x2, currentNum);
        PipeBarrier<PIPE_V>();
        Muls(y, y, value_, currentNum);
        PipeBarrier<PIPE_V>();
        Add(y, y, input, currentNum);
    }
    outputQueueY.EnQue(y);
    inputQueueX.FreeTensor(input);
    inputQueueX1.FreeTensor(x1);
    inputQueueX2.FreeTensor(x2);
}

template <typename T>
__aicore__ inline void Addcmul<T>::CopyOut(int64_t progress, int64_t currentNum)
{
    auto y = outputQueueY.template DeQue<T>();
    DataCopy(outputGMY[progress], y, currentNum);
    outputQueueY.FreeTensor(y);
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
