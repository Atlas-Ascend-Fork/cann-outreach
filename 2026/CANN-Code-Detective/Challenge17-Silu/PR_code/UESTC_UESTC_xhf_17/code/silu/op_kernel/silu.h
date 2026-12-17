/*!
 * \file silu.h
 * \brief Silu 算子 kernel 类定义
 */

#ifndef SILU_H
#define SILU_H

#include "kernel_operator.h"
#include "activation/sigmoid.h"
#include "kernel_tiling/kernel_tiling.h"
#include "silu_tiling_data.h"
#include "silu_tiling_key.h"

namespace NsSilu {

using namespace AscendC;

constexpr int32_t BUFFER_NUM = 2;

template <typename T>
class Silu {
public:
    __aicore__ inline Silu() = default;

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
    if (tilingData->blockFactor <= 0 || tilingData->ubFactor <= 0) {
        return;
    }
    const int64_t start = static_cast<int64_t>(GetBlockIdx()) * tilingData->blockFactor;
    if (start >= tilingData->totalNum) {
        return;
    }
    const int64_t remaining = tilingData->totalNum - start;
    blockLength_ = remaining < tilingData->blockFactor ? remaining : tilingData->blockFactor;
    ubLength_ = tilingData->ubFactor;

    inputGMX.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x) + start, blockLength_);
    outputGMY.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(y) + start, blockLength_);
    pipe.InitBuffer(inputQueueX, BUFFER_NUM, ubLength_ * sizeof(T));
    pipe.InitBuffer(outputQueueY, BUFFER_NUM, ubLength_ * sizeof(T));
}

template <typename T>
__aicore__ inline void Silu<T>::CopyIn(int64_t progress, int64_t currentNum)
{
    auto input = inputQueueX.template AllocTensor<T>();
    const auto bytes = static_cast<uint32_t>(currentNum * sizeof(T));
    const DataCopyExtParams copy{1, bytes, 0, 0, 0};
    const DataCopyPadExtParams<T> pad{false, 0, 0, 0};
    DataCopyPad(input, inputGMX[progress], copy, pad);
    inputQueueX.EnQue(input);
}

template <typename T>
__aicore__ inline void Silu<T>::Compute(int64_t currentNum)
{
    auto input = inputQueueX.template DeQue<T>();
    auto output = outputQueueY.template AllocTensor<T>();
    const auto count = static_cast<uint32_t>(currentNum);
    AscendC::Sigmoid(output, input, count);
    PipeBarrier<PIPE_V>();
    Mul(output, input, output, count);
    outputQueueY.EnQue(output);
    inputQueueX.FreeTensor(input);
}

template <typename T>
__aicore__ inline void Silu<T>::CopyOut(int64_t progress, int64_t currentNum)
{
    auto output = outputQueueY.template DeQue<T>();
    const auto bytes = static_cast<uint32_t>(currentNum * sizeof(T));
    const DataCopyExtParams copy{1, bytes, 0, 0, 0};
    DataCopyPad(outputGMY[progress], output, copy);
    outputQueueY.FreeTensor(output);
}

template <typename T>
__aicore__ inline void Silu<T>::Process()
{
    for (int64_t offset = 0; offset < blockLength_; offset += ubLength_) {
        const int64_t remaining = blockLength_ - offset;
        const int64_t count = remaining < ubLength_ ? remaining : ubLength_;
        CopyIn(offset, count);
        Compute(count);
        CopyOut(offset, count);
    }
}

} // namespace NsSilu
#endif // SILU_H
