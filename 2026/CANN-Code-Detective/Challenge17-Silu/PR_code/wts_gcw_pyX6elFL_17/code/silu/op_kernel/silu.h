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
constexpr uint32_t DMA_BLOCK_BYTES = 32;

template <typename T>
class Silu {
public:
    __aicore__ inline Silu() = default;
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, const SiluTilingData* tilingData);
    __aicore__ inline void Process();

private:
    __aicore__ inline void CopyIn(int64_t offset, uint32_t count);
    __aicore__ inline void CopyOut(int64_t offset, uint32_t count);
    __aicore__ inline void Compute(uint32_t count);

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
    inputGMX.SetGlobalBuffer((__gm__ T*)x + offset, blockLength_);
    outputGMY.SetGlobalBuffer((__gm__ T*)y + offset, blockLength_);
    pipe.InitBuffer(inputQueueX, BUFFER_NUM, ubLength_ * sizeof(T));
    pipe.InitBuffer(outputQueueY, BUFFER_NUM, ubLength_ * sizeof(T));
}

template <typename T>
__aicore__ inline void Silu<T>::CopyIn(int64_t offset, uint32_t count)
{
    auto input = inputQueueX.AllocTensor<T>();
    const uint32_t bytes = count * sizeof(T);
    if (bytes % DMA_BLOCK_BYTES == 0) {
        DataCopy(input, inputGMX[offset], count);
    } else {
        const DataCopyExtParams copyParams{1, bytes, 0, 0, 0};
        const DataCopyPadExtParams<T> padParams{false, 0, 0, 0};
        DataCopyPad(input, inputGMX[offset], copyParams, padParams);
    }
    inputQueueX.EnQue(input);
}

template <typename T>
__aicore__ inline void Silu<T>::Compute(uint32_t count)
{
    auto input = inputQueueX.DeQue<T>();
    auto output = outputQueueY.AllocTensor<T>();
    Sigmoid(output, input, count);
    PipeBarrier<PIPE_V>();
    Mul(output, output, input, count);
    outputQueueY.EnQue(output);
    inputQueueX.FreeTensor(input);
}

template <typename T>
__aicore__ inline void Silu<T>::CopyOut(int64_t offset, uint32_t count)
{
    auto output = outputQueueY.DeQue<T>();
    const uint32_t bytes = count * sizeof(T);
    if (bytes % DMA_BLOCK_BYTES == 0) {
        DataCopy(outputGMY[offset], output, count);
    } else {
        const DataCopyExtParams copyParams{1, bytes, 0, 0, 0};
        DataCopyPad(outputGMY[offset], output, copyParams);
    }
    outputQueueY.FreeTensor(output);
}

template <typename T>
__aicore__ inline void Silu<T>::Process()
{
    for (int64_t offset = 0; offset < blockLength_; offset += ubLength_) {
        const int64_t remaining = blockLength_ - offset;
        const uint32_t count = static_cast<uint32_t>(remaining < ubLength_ ? remaining : ubLength_);
        CopyIn(offset, count);
        Compute(count);
        CopyOut(offset, count);
    }
}

} // namespace NsSilu
#endif // SILU_H
