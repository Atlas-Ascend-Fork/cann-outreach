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
    __aicore__ inline void CopyIn(int64_t progress, int64_t currentNum);
    __aicore__ inline void CopyOut(int64_t progress, int64_t currentNum);
    __aicore__ inline void Compute(int64_t currentNum);

private:
    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueueX1;
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueueX2;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outputQueueY;
    TBuf<QuePosition::VECCALC> maskBuffer;
    TBuf<QuePosition::VECCALC> onesBuffer;
    TBuf<QuePosition::VECCALC> selectedBuffer;

    GlobalTensor<T> inputGMX1;
    GlobalTensor<T> inputGMX2;
    GlobalTensor<uint8_t> outputGMY;

    int64_t blockLength_ = 0;
    int64_t ubLength_ = 0;
};

template <typename T>
__aicore__ inline void LessEqual<T>::Init(GM_ADDR x1, GM_ADDR x2, GM_ADDR y, const LessEqualTilingData* tilingData)
{
    const int64_t offset = static_cast<int64_t>(GetBlockIdx()) * tilingData->blockFactor;
    const int64_t remaining = tilingData->totalNum - offset;
    blockLength_ = remaining < tilingData->blockFactor ? remaining : tilingData->blockFactor;
    ubLength_ = tilingData->ubFactor;

    inputGMX1.SetGlobalBuffer((__gm__ T*)x1 + offset, blockLength_);
    inputGMX2.SetGlobalBuffer((__gm__ T*)x2 + offset, blockLength_);
    outputGMY.SetGlobalBuffer(y + offset, blockLength_);

    const auto tileElements = static_cast<uint32_t>(ubLength_);
    pipe.InitBuffer(inputQueueX1, BUFFER_NUM, tileElements * sizeof(T));
    pipe.InitBuffer(inputQueueX2, BUFFER_NUM, tileElements * sizeof(T));
    pipe.InitBuffer(outputQueueY, BUFFER_NUM, tileElements * sizeof(uint8_t));
    pipe.InitBuffer(maskBuffer, tileElements / 8);
    pipe.InitBuffer(onesBuffer, tileElements * sizeof(half));
    pipe.InitBuffer(selectedBuffer, tileElements * sizeof(half));

    auto ones = onesBuffer.Get<half>();
    Duplicate(ones, static_cast<half>(1.0f), static_cast<int32_t>(tileElements));
}

template <typename T>
__aicore__ inline void LessEqual<T>::CopyIn(int64_t progress, int64_t currentNum)
{
    auto x1Local = inputQueueX1.AllocTensor<T>();
    auto x2Local = inputQueueX2.AllocTensor<T>();
    const auto count = static_cast<uint32_t>(currentNum);
    DataCopy(x1Local, inputGMX1[progress], count);
    DataCopy(x2Local, inputGMX2[progress], count);
    inputQueueX1.EnQue(x1Local);
    inputQueueX2.EnQue(x2Local);
}

template <typename T>
__aicore__ inline void LessEqual<T>::Compute(int64_t currentNum)
{
    auto x1Local = inputQueueX1.DeQue<T>();
    auto x2Local = inputQueueX2.DeQue<T>();
    auto yLocal = outputQueueY.AllocTensor<uint8_t>();
    auto mask = maskBuffer.Get<uint8_t>();
    auto ones = onesBuffer.Get<half>();
    auto selected = selectedBuffer.Get<half>();

    const auto count = static_cast<int32_t>(currentNum);
    // Compare at the input precision. Select expands one packed bit per lane.
    Compare(mask, x1Local, x2Local, CMPMODE::LE, static_cast<uint32_t>(count));
    PipeBarrier<PIPE_V>();
    Select(selected, mask, ones, static_cast<half>(0.0f), SELMODE::VSEL_TENSOR_SCALAR_MODE, count);
    PipeBarrier<PIPE_V>();
    Cast(yLocal, selected, RoundMode::CAST_TRUNC, count);

    outputQueueY.EnQue(yLocal);
    inputQueueX1.FreeTensor(x1Local);
    inputQueueX2.FreeTensor(x2Local);
}

template <typename T>
__aicore__ inline void LessEqual<T>::CopyOut(int64_t progress, int64_t currentNum)
{
    auto yLocal = outputQueueY.DeQue<uint8_t>();
    DataCopy(outputGMY[progress], yLocal, static_cast<uint32_t>(currentNum));
    outputQueueY.FreeTensor(yLocal);
}

template <typename T>
__aicore__ inline void LessEqual<T>::Process()
{
    for (int64_t offset = 0; offset < blockLength_; offset += ubLength_) {
        const int64_t remaining = blockLength_ - offset;
        const int64_t count = remaining < ubLength_ ? remaining : ubLength_;
        CopyIn(offset, count);
        Compute(count);
        CopyOut(offset, count);
    }
}

} // namespace NsLessEqual
#endif // LESSEQUAL_H
