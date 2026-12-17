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
    __aicore__ inline void CopyIn(int64_t offset, uint32_t count);
    __aicore__ inline void CopyOut(int64_t offset, uint32_t count);
    __aicore__ inline void Compute(uint32_t count);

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
    const int64_t start = GetBlockIdx() * tilingData->blockFactor;
    const int64_t remaining = tilingData->totalNum - start;
    blockLength_ = remaining < tilingData->blockFactor ? remaining : tilingData->blockFactor;
    if (blockLength_ <= 0) {
        return;
    }
    ubLength_ = tilingData->ubFactor;
    inputGMX.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x) + start, blockLength_);
    outputGMY.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(y) + start, blockLength_);
    pipe.InitBuffer(inputQueueX, BUFFER_NUM, ubLength_ * sizeof(T));
    pipe.InitBuffer(outputQueueY, BUFFER_NUM, ubLength_ * sizeof(T));
}

template <typename T>
__aicore__ inline void Silu<T>::CopyIn(int64_t offset, uint32_t count)
{
    LocalTensor<T> x = inputQueueX.AllocTensor<T>();
    DataCopyExtParams copy{1, static_cast<uint32_t>(count * sizeof(T)), 0, 0, 0};
    DataCopyPadExtParams<T> pad{false, 0, 0, 0};
    DataCopyPad(x, inputGMX[offset], copy, pad);
    inputQueueX.EnQue(x);
}

template <typename T>
__aicore__ inline void Silu<T>::Compute(uint32_t count)
{
    LocalTensor<T> x = inputQueueX.DeQue<T>();
    LocalTensor<T> y = outputQueueY.AllocTensor<T>();
    // Keep x intact and reuse the output for the sigmoid factors.
    AscendC::Sigmoid(y, x, count);
    PipeBarrier<PIPE_V>();
    Mul(y, x, y, count);
    outputQueueY.EnQue(y);
    inputQueueX.FreeTensor(x);
}

template <typename T>
__aicore__ inline void Silu<T>::CopyOut(int64_t offset, uint32_t count)
{
    LocalTensor<T> y = outputQueueY.DeQue<T>();
    DataCopyExtParams copy{1, static_cast<uint32_t>(count * sizeof(T)), 0, 0, 0};
    DataCopyPad(outputGMY[offset], y, copy);
    outputQueueY.FreeTensor(y);
}

template <typename T>
__aicore__ inline void Silu<T>::Process()
{
    for (int64_t offset = 0; offset < blockLength_; offset += ubLength_) {
        const int64_t left = blockLength_ - offset;
        const uint32_t count = static_cast<uint32_t>(left < ubLength_ ? left : ubLength_);
        CopyIn(offset, count);
        Compute(count);
        CopyOut(offset, count);
    }
}

} // namespace NsSilu
#endif // SILU_H
