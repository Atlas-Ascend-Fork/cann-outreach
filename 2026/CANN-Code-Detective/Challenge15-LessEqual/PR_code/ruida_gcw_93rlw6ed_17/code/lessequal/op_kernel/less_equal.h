/*!
 * \file less_equal.h
 * \brief LessEqual: preserve comparison precision and emit one byte per bool.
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
constexpr int64_t MAX_TILE_ELEMENTS = 1024;

template <typename T>
class LessEqual {
public:
    __aicore__ inline LessEqual() {};
    __aicore__ inline void Init(GM_ADDR x1, GM_ADDR x2, GM_ADDR y, const LessEqualTilingData* tilingData);
    __aicore__ inline void Process();
private:
    __aicore__ inline void CopyIn(int64_t progress, int64_t currentNum);
    __aicore__ inline void CopyOut(int64_t progress, int64_t currentNum);
    __aicore__ inline void Compute(int64_t currentNum);
    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueueX1;
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueueX2;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outputQueueY;
    TBuf<TPosition::VECCALC> maskBuffer;
    TBuf<TPosition::VECCALC> trueBuffer;
    TBuf<TPosition::VECCALC> falseBuffer;
    GlobalTensor<T> inputGMX1;
    GlobalTensor<T> inputGMX2;
    GlobalTensor<uint8_t> outputGMY;
    int64_t blockLength_ = 0;
    int64_t ubLength_ = 0;
};

template <typename T>
__aicore__ inline void LessEqual<T>::Init(GM_ADDR x1, GM_ADDR x2, GM_ADDR y, const LessEqualTilingData* tilingData)
{
    const int64_t offset = GetBlockIdx() * tilingData->blockFactor;
    const int64_t remaining = tilingData->totalNum - offset;
    blockLength_ = remaining < tilingData->blockFactor ? remaining : tilingData->blockFactor;
    ubLength_ = tilingData->ubFactor < MAX_TILE_ELEMENTS ? tilingData->ubFactor : MAX_TILE_ELEMENTS;
    if (blockLength_ <= 0 || ubLength_ <= 0) {
        blockLength_ = 0;
        return;
    }
    inputGMX1.SetGlobalBuffer((__gm__ T*)x1 + offset, blockLength_);
    inputGMX2.SetGlobalBuffer((__gm__ T*)x2 + offset, blockLength_);
    outputGMY.SetGlobalBuffer((__gm__ uint8_t*)y + offset, blockLength_);
    pipe.InitBuffer(inputQueueX1, BUFFER_NUM, ubLength_ * sizeof(T));
    pipe.InitBuffer(inputQueueX2, BUFFER_NUM, ubLength_ * sizeof(T));
    pipe.InitBuffer(outputQueueY, BUFFER_NUM, ubLength_ * sizeof(uint8_t));
    pipe.InitBuffer(maskBuffer, ((ubLength_ + 255) / 256) * 32);
    pipe.InitBuffer(trueBuffer, ubLength_ * sizeof(half));
    pipe.InitBuffer(falseBuffer, ubLength_ * sizeof(half));
}

template <typename T>
__aicore__ inline void LessEqual<T>::CopyIn(int64_t progress, int64_t currentNum)
{
    LocalTensor<T> x1Local = inputQueueX1.template AllocTensor<T>();
    LocalTensor<T> x2Local = inputQueueX2.template AllocTensor<T>();
    DataCopyExtParams copy{1, static_cast<uint32_t>(currentNum * sizeof(T)), 0, 0, 0};
    DataCopyPadExtParams<T> pad{false, 0, 0, static_cast<T>(0)};
    DataCopyPad(x1Local, inputGMX1[progress], copy, pad);
    DataCopyPad(x2Local, inputGMX2[progress], copy, pad);
    inputQueueX1.EnQue(x1Local);
    inputQueueX2.EnQue(x2Local);
}

template <typename T>
__aicore__ inline void LessEqual<T>::Compute(int64_t currentNum)
{
    LocalTensor<T> x1Local = inputQueueX1.template DeQue<T>();
    LocalTensor<T> x2Local = inputQueueX2.template DeQue<T>();
    LocalTensor<uint8_t> yLocal = outputQueueY.template AllocTensor<uint8_t>();
    LocalTensor<uint8_t> mask = maskBuffer.Get<uint8_t>();
    LocalTensor<half> trueValue = trueBuffer.Get<half>();
    LocalTensor<half> falseValue = falseBuffer.Get<half>();
    const uint32_t count = static_cast<uint32_t>(currentNum);
    Compare(mask, x1Local, x2Local, CMPMODE::LE, count);
    Duplicate(trueValue, static_cast<half>(1), count);
    Duplicate(falseValue, static_cast<half>(0), count);
    PipeBarrier<PIPE_V>();
    // Compare has consumed x1, so reuse its storage for exact half 0/1 values.
    LocalTensor<half> selected = x1Local.template ReinterpretCast<half>();
    Select(selected, mask, trueValue, falseValue, SELMODE::VSEL_TENSOR_TENSOR_MODE, count);
    PipeBarrier<PIPE_V>();
    Cast(yLocal, selected, RoundMode::CAST_TRUNC, count);
    outputQueueY.EnQue(yLocal);
    inputQueueX1.FreeTensor(x1Local);
    inputQueueX2.FreeTensor(x2Local);
}

template <typename T>
__aicore__ inline void LessEqual<T>::CopyOut(int64_t progress, int64_t currentNum)
{
    LocalTensor<uint8_t> yLocal = outputQueueY.template DeQue<uint8_t>();
    DataCopyExtParams copy{1, static_cast<uint32_t>(currentNum), 0, 0, 0};
    DataCopyPad(outputGMY[progress], yLocal, copy);
    outputQueueY.FreeTensor(yLocal);
}

template <typename T>
__aicore__ inline void LessEqual<T>::Process()
{
    for (int64_t progress = 0; progress < blockLength_; progress += ubLength_) {
        const int64_t left = blockLength_ - progress;
        const int64_t currentNum = left < ubLength_ ? left : ubLength_;
        CopyIn(progress, currentNum);
        Compute(currentNum);
        CopyOut(progress, currentNum);
    }
}
} // namespace NsLessEqual
#endif
