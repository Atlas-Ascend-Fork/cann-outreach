/*!
 * \file less_equal.h
 * \brief LessEqual 算子 kernel 类定义
 */

#ifndef LESSEQUAL_H
#define LESSEQUAL_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "less_equal_tiling_data.h"
#include "less_equal_tiling_key.h"

namespace NsLessEqual {

using namespace AscendC;

constexpr int32_t BUFFER_NUM = 2;

template <typename T>
class LessEqual {
public:
    __aicore__ inline LessEqual(){};

    __aicore__ inline void Init(GM_ADDR x1, GM_ADDR x2, GM_ADDR y, const LessEqualTilingData* tilingData);
    __aicore__ inline void Process();

private:
    __aicore__ inline void CopyIn(int64_t offset, uint32_t count);
    __aicore__ inline void CopyOut(int64_t offset, uint32_t count);
    __aicore__ inline void Compute(uint32_t count);

private:
    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueueX1;
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueueX2;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outputQueueY;
    TBuf<TPosition::VECCALC> maskBuffer;
    TBuf<TPosition::VECCALC> trueBuffer;
    TBuf<TPosition::VECCALC> falseBuffer;
    TBuf<TPosition::VECCALC> selectedBuffer;

    GlobalTensor<T> inputGMX1;
    GlobalTensor<T> inputGMX2;
    GlobalTensor<uint8_t> outputGMY;

    int64_t blockLength_ = 0;
    int64_t ubLength_ = 0;
};

template <typename T>
__aicore__ inline void LessEqual<T>::Init(GM_ADDR x1, GM_ADDR x2, GM_ADDR y, const LessEqualTilingData* tilingData)
{
    const int64_t blockOffset = static_cast<int64_t>(GetBlockIdx()) * tilingData->blockFactor;
    const int64_t remaining = tilingData->totalNum - blockOffset;
    blockLength_ = remaining < tilingData->blockFactor ? remaining : tilingData->blockFactor;
    ubLength_ = tilingData->ubFactor;

    inputGMX1.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x1) + blockOffset, blockLength_);
    inputGMX2.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x2) + blockOffset, blockLength_);
    outputGMY.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(y) + blockOffset, blockLength_);

    pipe.InitBuffer(inputQueueX1, BUFFER_NUM, ubLength_ * sizeof(T));
    pipe.InitBuffer(inputQueueX2, BUFFER_NUM, ubLength_ * sizeof(T));
    pipe.InitBuffer(outputQueueY, BUFFER_NUM, ubLength_ * sizeof(uint8_t));
    pipe.InitBuffer(maskBuffer, ubLength_ / 8);
    pipe.InitBuffer(trueBuffer, ubLength_ * sizeof(half));
    pipe.InitBuffer(falseBuffer, ubLength_ * sizeof(half));
    pipe.InitBuffer(selectedBuffer, ubLength_ * sizeof(half));

    Duplicate(trueBuffer.Get<half>(), static_cast<half>(1), ubLength_);
    Duplicate(falseBuffer.Get<half>(), static_cast<half>(0), ubLength_);
}

template <typename T>
__aicore__ inline void LessEqual<T>::CopyIn(int64_t offset, uint32_t count)
{
    LocalTensor<T> x1 = inputQueueX1.AllocTensor<T>();
    LocalTensor<T> x2 = inputQueueX2.AllocTensor<T>();
    DataCopy(x1, inputGMX1[offset], count);
    DataCopy(x2, inputGMX2[offset], count);
    inputQueueX1.EnQue(x1);
    inputQueueX2.EnQue(x2);
}

template <typename T>
__aicore__ inline void LessEqual<T>::Compute(uint32_t count)
{
    LocalTensor<T> x1 = inputQueueX1.DeQue<T>();
    LocalTensor<T> x2 = inputQueueX2.DeQue<T>();
    LocalTensor<uint8_t> mask = maskBuffer.Get<uint8_t>();
    LocalTensor<half> selected = selectedBuffer.Get<half>();
    LocalTensor<uint8_t> y = outputQueueY.AllocTensor<uint8_t>();

    Compare(mask, x1, x2, CMPMODE::LE, count);
    PipeBarrier<PIPE_V>();
    // The packed mask has one bit per element. The selected values are exactly 0 or 1.
    Select(selected, mask, trueBuffer.Get<half>(), falseBuffer.Get<half>(),
           SELMODE::VSEL_TENSOR_TENSOR_MODE, count);
    PipeBarrier<PIPE_V>();
    Cast(y, selected, RoundMode::CAST_NONE, count);

    outputQueueY.EnQue(y);
    inputQueueX1.FreeTensor(x1);
    inputQueueX2.FreeTensor(x2);
}

template <typename T>
__aicore__ inline void LessEqual<T>::CopyOut(int64_t offset, uint32_t count)
{
    LocalTensor<uint8_t> y = outputQueueY.DeQue<uint8_t>();
    DataCopy(outputGMY[offset], y, count);
    outputQueueY.FreeTensor(y);
}

template <typename T>
__aicore__ inline void LessEqual<T>::Process()
{
    for (int64_t offset = 0; offset < blockLength_; offset += ubLength_) {
        const int64_t remaining = blockLength_ - offset;
        const uint32_t count = static_cast<uint32_t>(remaining < ubLength_ ? remaining : ubLength_);
        CopyIn(offset, count);
        Compute(count);
        CopyOut(offset, count);
    }
}

} // namespace NsLessEqual
#endif // LESSEQUAL_H
