/*!
 * \file less_equal.h
 * \brief LessEqual operator kernel implementation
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
constexpr int64_t ONE_REPEAT_BYTE_SIZE = 256;
constexpr int64_t MASK_BIT_NUM = 8;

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
    TBuf<TPosition::VECCALC> cmpMaskBuf;
    TBuf<TPosition::VECCALC> onesBuf;
    TBuf<TPosition::VECCALC> halfBuf;

    GlobalTensor<T> inputGMX1;
    GlobalTensor<T> inputGMX2;
    GlobalTensor<uint8_t> outputGMY;

    int64_t blockLength_ = 0;
    int64_t ubLength_ = 0;
};

template <typename T>
__aicore__ inline void LessEqual<T>::Init(GM_ADDR x1, GM_ADDR x2, GM_ADDR y, const LessEqualTilingData* tilingData)
{
    const int64_t totalNum = tilingData->totalNum;
    const int64_t blockFactor = tilingData->blockFactor;
    const int64_t blockStart = static_cast<int64_t>(GetBlockIdx()) * blockFactor;

    // Each block handles its own slice of the input.
    blockLength_ = totalNum - blockStart;
    if (blockLength_ < 0) {
        blockLength_ = 0;
    } else if (blockLength_ > blockFactor) {
        blockLength_ = blockFactor;
    }
    ubLength_ = tilingData->ubFactor;

    inputGMX1.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x1) + blockStart, blockLength_);
    inputGMX2.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x2) + blockStart, blockLength_);
    outputGMY.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(y) + blockStart, blockLength_);

    pipe.InitBuffer(inputQueueX1, BUFFER_NUM, ubLength_ * static_cast<int64_t>(sizeof(T)));
    pipe.InitBuffer(inputQueueX2, BUFFER_NUM, ubLength_ * static_cast<int64_t>(sizeof(T)));
    pipe.InitBuffer(outputQueueY, BUFFER_NUM, ubLength_ * static_cast<int64_t>(sizeof(uint8_t)));
    pipe.InitBuffer(cmpMaskBuf, ubLength_ / MASK_BIT_NUM);
    pipe.InitBuffer(onesBuf, ubLength_ * static_cast<int64_t>(sizeof(half)));
    pipe.InitBuffer(halfBuf, ubLength_ * static_cast<int64_t>(sizeof(half)));
}

template <typename T>
__aicore__ inline void LessEqual<T>::CopyIn(int64_t progress, int64_t currentNum)
{
    LocalTensor<T> x1Local = inputQueueX1.AllocTensor<T>();
    LocalTensor<T> x2Local = inputQueueX2.AllocTensor<T>();

    // The tail block may not be 32Byte aligned, so use DataCopyPad.
    DataCopyExtParams copyParams{1, static_cast<uint32_t>(currentNum * static_cast<int64_t>(sizeof(T))), 0, 0, 0};
    DataCopyPadExtParams<T> padParams{false, 0, 0, 0};
    DataCopyPad(x1Local, inputGMX1[static_cast<uint32_t>(progress)], copyParams, padParams);
    DataCopyPad(x2Local, inputGMX2[static_cast<uint32_t>(progress)], copyParams, padParams);

    inputQueueX1.EnQue(x1Local);
    inputQueueX2.EnQue(x2Local);
}

template <typename T>
__aicore__ inline void LessEqual<T>::Compute(int64_t currentNum)
{
    LocalTensor<T> x1Local = inputQueueX1.DeQue<T>();
    LocalTensor<T> x2Local = inputQueueX2.DeQue<T>();
    LocalTensor<uint8_t> yLocal = outputQueueY.AllocTensor<uint8_t>();

    LocalTensor<uint8_t> cmpMaskLocal = cmpMaskBuf.Get<uint8_t>();
    LocalTensor<half> onesLocal = onesBuf.Get<half>();
    LocalTensor<half> yHalfLocal = halfBuf.Get<half>();

    // Compare works on a multiple of 256 bytes, so align the compute length up.
    const int64_t numPerRepeat = ONE_REPEAT_BYTE_SIZE / static_cast<int64_t>(sizeof(T));
    const int64_t alignedNum = (currentNum + numPerRepeat - 1) / numPerRepeat * numPerRepeat;
    const uint32_t calCount = static_cast<uint32_t>(alignedNum);

    // 1. Element-wise compare, result is stored as a bit mask.
    Compare(cmpMaskLocal, x1Local, x2Local, CMPMODE::LE, calCount);
    // 2. Select 1.0 / 0.0 by mask, bool output needs a half intermediate.
    Duplicate(onesLocal, static_cast<half>(1.0), calCount);
    Select(yHalfLocal, cmpMaskLocal, onesLocal, static_cast<half>(0.0), SELMODE::VSEL_TENSOR_SCALAR_MODE, calCount);
    // 3. Convert half to uint8 (bool).
    Cast(yLocal, yHalfLocal, RoundMode::CAST_NONE, calCount);

    outputQueueY.EnQue<uint8_t>(yLocal);
    inputQueueX1.FreeTensor(x1Local);
    inputQueueX2.FreeTensor(x2Local);
}

template <typename T>
__aicore__ inline void LessEqual<T>::CopyOut(int64_t progress, int64_t currentNum)
{
    LocalTensor<uint8_t> yLocal = outputQueueY.DeQue<uint8_t>();

    DataCopyExtParams copyParams{1, static_cast<uint32_t>(currentNum * static_cast<int64_t>(sizeof(uint8_t))), 0, 0, 0};
    DataCopyPad(outputGMY[static_cast<uint32_t>(progress)], yLocal, copyParams);

    outputQueueY.FreeTensor(yLocal);
}

template <typename T>
__aicore__ inline void LessEqual<T>::Process()
{
    int64_t offset = 0;
    while (offset < blockLength_) {
        int64_t currentNum = blockLength_ - offset;
        if (currentNum > ubLength_) {
            currentNum = ubLength_;
        }
        CopyIn(offset, currentNum);
        Compute(currentNum);
        CopyOut(offset, currentNum);
        offset += currentNum;
    }
}

} // namespace NsLessEqual
#endif // LESSEQUAL_H
