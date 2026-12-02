/*!
 * \file exp.h
 * \brief Exp 算子 kernel 类定义
 */

#ifndef EXP_H
#define EXP_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "exp_tiling_data.h"
#include "exp_tiling_key.h"

namespace NsExp {

using namespace AscendC;

constexpr int32_t BUFFER_NUM = 1;

template <typename T>
class Exp {
public:
    __aicore__ inline Exp(){};

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, const ExpTilingData* tilingData);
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
__aicore__ inline void Exp<T>::Init(GM_ADDR x, GM_ADDR y, const ExpTilingData* tilingData)
{
    // TODO: 实现 Init 逻辑
    int start = tilingData->blockFactor * GetBlockIdx();
    blockLength_ = tilingData->blockFactor;
    inputGMX.SetGlobalBuffer((__gm__ T*)(x) + start, tilingData->blockFactor);
    outputGMY.SetGlobalBuffer((__gm__ T*)(y) + start, tilingData->blockFactor);
    pipe.InitBuffer(inputQueueX, 1, tilingData->blockFactor * sizeof(T));
    pipe.InitBuffer(outputQueueY, 1, tilingData->blockFactor * sizeof(T));
}

template <typename T>
__aicore__ inline void Exp<T>::CopyIn(int64_t progress, int64_t currentNum)
{
    // TODO: 实现 CopyIn 逻辑
}

template <typename T>
__aicore__ inline void Exp<T>::Compute(int64_t currentNum)
{
    // TODO: 实现 Compute 逻辑
}

template <typename T>
__aicore__ inline void Exp<T>::CopyOut(int64_t progress, int64_t currentNum)
{
    // TODO: 实现 CopyOut 逻辑
}

template <typename T>
__aicore__ inline void Exp<T>::Process()
{
    LocalTensor<T> xLocal = inputQueueX.AllocTensor<T>();
    LocalTensor<T> yLocal = outputQueueY.AllocTensor<T>();
    DataCopy(xLocal, inputGMX, blockLength_);
    inputQueueX.EnQue(xLocal);
    xLocal = inputQueueX.DeQue<T>();
    AscendC::Exp(yLocal, xLocal, blockLength_);
    DataCopy(outputGMY, yLocal, blockLength_);
    inputQueueX.FreeTensor(xLocal);
    outputQueueY.FreeTensor(yLocal);
}

} // namespace NsExp
#endif // EXP_H
