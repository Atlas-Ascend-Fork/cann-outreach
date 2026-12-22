/*!
 * \file silu.h
 * \brief Silu 算子 kernel 类定义
 */

#ifndef SILU_H
#define SILU_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "silu_tiling_data.h"
#include "silu_tiling_key.h"

namespace NsSilu {

using namespace AscendC;

constexpr int32_t BUFFER_NUM = 2;

template <typename T>
class Silu {
public:
    __aicore__ inline Silu(){};

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, const SiluTilingData* tilingData);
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

// TODO: 实现具体的 kernel 逻辑
template <typename T>
__aicore__ inline void Silu<T>::Init(GM_ADDR x, GM_ADDR y, const SiluTilingData* tilingData)
{
    blockLength_=tilingData->blockFactor;
    ubLength_=tilingData->ubFactor;
    inputGMX.SetGlobalBuffer((__gm__ T*)x+blockLength_*GetBlockIdx(),blockLength_);
    outputGMY.SetGlobalBuffer((__gm__ T*)y+blockLength_*GetBlockIdx(),blockLength_);
    pipe.InitBuffer(inputQueueX,BUFFER_NUM,ubLength_*sizeof(T));
    pipe.InitBuffer(outputQueueY,BUFFER_NUM,ubLength_*sizeof(T));
}

template <typename T>
__aicore__ inline void Silu<T>::CopyIn(int64_t progress, int64_t currentNum)
{
    LocalTensor<T> xLocal=inputQueueX.AllocTensor<T>();
    DataCopy(xLocal,inputGMX[progress*ubLength_],(uint32_t)currentNum);
    inputQueueX.EnQue(xLocal);
}

template <typename T>
__aicore__ inline void Silu<T>::Compute(int64_t currentNum)
{
    LocalTensor<T> xLocal=inputQueueX.DeQue<T>();
    LocalTensor<T> yLocal=outputQueueY.AllocTensor<T>();
    int32_t n=(int32_t)currentNum;
Sigmoid(yLocal,xLocal,n);
    Mul(yLocal,xLocal,yLocal,n);
    outputQueueY.EnQue(yLocal);
    inputQueueX.FreeTensor(xLocal);
}

template <typename T>
__aicore__ inline void Silu<T>::CopyOut(int64_t progress, int64_t currentNum)
{
    LocalTensor<T> yLocal=outputQueueY.DeQue<T>();
    DataCopy(outputGMY[progress*ubLength_],yLocal,(uint32_t)currentNum);
    outputQueueY.FreeTensor(yLocal);
}

template <typename T>
__aicore__ inline void Silu<T>::Process()
{
    for(int64_t i=0;i<blockLength_/ubLength_;i++) CopyIn(i,ubLength_),Compute(ubLength_),CopyOut(i,ubLength_);
}

} // namespace NsSilu
#endif // SILU_H
