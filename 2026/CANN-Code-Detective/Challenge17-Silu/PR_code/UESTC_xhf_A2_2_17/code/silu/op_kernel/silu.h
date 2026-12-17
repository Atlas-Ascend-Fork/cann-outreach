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

template <typename T>
__aicore__ inline void Silu<T>::Init(GM_ADDR x, GM_ADDR y, const SiluTilingData* tilingData)
{
    const int64_t offset = static_cast<int64_t>(GetBlockIdx()) * tilingData->blockFactor;
    const int64_t remaining = tilingData->totalNum - offset;
    if (remaining <= 0) {
        return;
    }
    blockLength_ = remaining < tilingData->blockFactor ? remaining : tilingData->blockFactor;
    ubLength_ = tilingData->ubFactor;
    inputGMX.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x) + offset, blockLength_);
    outputGMY.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(y) + offset, blockLength_);
    pipe.InitBuffer(inputQueueX, BUFFER_NUM, ubLength_ * sizeof(T));
    pipe.InitBuffer(outputQueueY, BUFFER_NUM, ubLength_ * sizeof(T));
}

template <typename T>
__aicore__ inline void Silu<T>::CopyIn(int64_t offset, int64_t currentNum)
{
    auto x = inputQueueX.AllocTensor<T>();
    const uint32_t bytes = static_cast<uint32_t>(currentNum * sizeof(T));
    if (bytes % 32 == 0) {
        DataCopy(x, inputGMX[offset], static_cast<uint32_t>(currentNum));
    } else {
        const DataCopyExtParams copy{1, bytes, 0, 0, 0};
        DataCopyPad(x, inputGMX[offset], copy, DataCopyPadExtParams<T>{false, 0, 0, 0});
    }
    inputQueueX.EnQue(x);
}

template <typename T>
__aicore__ inline void Silu<T>::Compute(int64_t currentNum)
{
    auto x = inputQueueX.DeQue<T>();
    auto y = outputQueueY.AllocTensor<T>();
    const auto count = static_cast<uint32_t>(currentNum);
    Sigmoid(y, x, count);
    PipeBarrier<PIPE_V>();
    Mul(y, x, y, count);
    outputQueueY.EnQue(y);
    inputQueueX.FreeTensor(x);
}

template <typename T>
__aicore__ inline void Silu<T>::CopyOut(int64_t offset, int64_t currentNum)
{
    auto y = outputQueueY.DeQue<T>();
    const uint32_t bytes = static_cast<uint32_t>(currentNum * sizeof(T));
    if (bytes % 32 == 0) {
        DataCopy(outputGMY[offset], y, static_cast<uint32_t>(currentNum));
    } else {
        DataCopyPad(outputGMY[offset], y, DataCopyExtParams{1, bytes, 0, 0, 0});
    }
    outputQueueY.FreeTensor(y);
}

template <typename T>
__aicore__ inline void Silu<T>::Process()
{
    for (int64_t offset = 0; offset < blockLength_; offset += ubLength_) {
        const int64_t remaining = blockLength_ - offset;
        const int64_t currentNum = remaining < ubLength_ ? remaining : ubLength_;
        CopyIn(offset, currentNum);
        Compute(currentNum);
        CopyOut(offset, currentNum);
    }
}

} // namespace NsSilu
#endif // SILU_H
