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
    __aicore__ inline void Init(GM_ADDR x1, GM_ADDR x2, GM_ADDR y, const LessEqualTilingData* tilingData);
    __aicore__ inline void Process();

private:
    __aicore__ inline void CopyIn(int64_t progress, int64_t currentNum);
    __aicore__ inline void CopyOut(int64_t progress, int64_t currentNum);
    __aicore__ inline void Compute(int64_t currentNum);

private:
    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueueX;
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueueX2;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outputQueueY;
    TBuf<QuePosition::VECCALC> maskBuffer, oneBuffer, zeroBuffer, selectionBuffer;

    GlobalTensor<T> inputGMX;
    GlobalTensor<T> inputGMX2;
    GlobalTensor<uint8_t> outputGMY;

    int64_t blockLength_ = 0;
    int64_t ubLength_ = 0;
};

template <typename T>
__aicore__ inline void LessEqual<T>::Init(GM_ADDR x1, GM_ADDR x2, GM_ADDR y, const LessEqualTilingData* tilingData)
{
    if (tilingData == nullptr || tilingData->blockFactor <= 0 || tilingData->ubFactor <= 0 ||
        tilingData->ubFactor % LESS_EQUAL_VECTOR_ALIGN != 0) {
        return;
    }
    const int64_t start = GetBlockIdx() * tilingData->blockFactor;
    if (start >= tilingData->totalNum) {
        return;
    }
    const int64_t remaining = tilingData->totalNum - start;
    blockLength_ = remaining < tilingData->blockFactor ? remaining : tilingData->blockFactor;
    ubLength_ = tilingData->ubFactor;
    inputGMX.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x1) + start, blockLength_);
    inputGMX2.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x2) + start, blockLength_);
    outputGMY.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(y) + start, blockLength_);
    pipe.InitBuffer(inputQueueX, BUFFER_NUM, ubLength_ * sizeof(T));
    pipe.InitBuffer(inputQueueX2, BUFFER_NUM, ubLength_ * sizeof(T));
    pipe.InitBuffer(outputQueueY, BUFFER_NUM, ubLength_);
    pipe.InitBuffer(maskBuffer, (ubLength_ / 8 + 31) / 32 * 32);
    pipe.InitBuffer(oneBuffer, ubLength_ * sizeof(T));
    pipe.InitBuffer(zeroBuffer, ubLength_ * sizeof(T));
    pipe.InitBuffer(selectionBuffer, ubLength_ * sizeof(T));
}

template <typename T>
__aicore__ inline void LessEqual<T>::CopyIn(int64_t progress, int64_t currentNum)
{
    auto a = inputQueueX.AllocTensor<T>();
    auto b = inputQueueX2.AllocTensor<T>();
    const DataCopyExtParams copy{1, static_cast<uint32_t>(currentNum * sizeof(T)), 0, 0, 0};
    const DataCopyPadExtParams<T> pad{false, 0, 0, 0};
    DataCopyPad(a, inputGMX[progress], copy, pad);
    DataCopyPad(b, inputGMX2[progress], copy, pad);
    inputQueueX.EnQue(a);
    inputQueueX2.EnQue(b);
}

template <typename T>
__aicore__ inline void LessEqual<T>::Compute(int64_t currentNum)
{
    const uint32_t count = static_cast<uint32_t>(
        (currentNum + LESS_EQUAL_VECTOR_ALIGN - 1) / LESS_EQUAL_VECTOR_ALIGN * LESS_EQUAL_VECTOR_ALIGN);
    auto a = inputQueueX.DeQue<T>();
    auto b = inputQueueX2.DeQue<T>();
    auto y = outputQueueY.AllocTensor<uint8_t>();
    auto mask = maskBuffer.Get<uint8_t>();
    auto one = oneBuffer.Get<T>();
    auto zero = zeroBuffer.Get<T>();
    auto selected = selectionBuffer.Get<T>();
    Compare(mask, a, b, CMPMODE::LE, count);
    Duplicate(one, static_cast<T>(1.0f), count);
    Duplicate(zero, static_cast<T>(0.0f), count);
    Select(selected, mask, one, zero, SELMODE::VSEL_TENSOR_TENSOR_MODE, count);
    if constexpr (sizeof(T) == sizeof(float)) {
        auto halfResult = zeroBuffer.Get<half>();
        Cast(halfResult, selected, RoundMode::CAST_RINT, count);
        Cast(y, halfResult, RoundMode::CAST_NONE, count);
    } else {
        Cast(y, selected, RoundMode::CAST_NONE, count);
    }
    inputQueueX.FreeTensor(a);
    inputQueueX2.FreeTensor(b);
    outputQueueY.EnQue(y);
}

template <typename T>
__aicore__ inline void LessEqual<T>::CopyOut(int64_t progress, int64_t currentNum)
{
    auto y = outputQueueY.DeQue<uint8_t>();
    const DataCopyExtParams copy{1, static_cast<uint32_t>(currentNum), 0, 0, 0};
    DataCopyPad(outputGMY[progress], y, copy);
    outputQueueY.FreeTensor(y);
}

template <typename T>
__aicore__ inline void LessEqual<T>::Process()
{
    if (ubLength_ <= 0) {
        return;
    }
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
