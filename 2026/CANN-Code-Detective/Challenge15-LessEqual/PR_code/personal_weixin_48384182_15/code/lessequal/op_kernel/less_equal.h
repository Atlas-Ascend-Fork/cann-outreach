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
constexpr int64_t BYTE_ALIGN = 128;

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
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueueX;
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueueX2;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outputQueueY;
    TBuf<TPosition::VECCALC> maskBuf;
    TBuf<TPosition::VECCALC> oneBuf;
    TBuf<TPosition::VECCALC> zeroBuf;
    TBuf<TPosition::VECCALC> tmpBuf;

    GlobalTensor<T> inputGMX;
    GlobalTensor<T> inputGMX2;
    GlobalTensor<uint8_t> outputGMY;

    int64_t blockLength_ = 0;
    int64_t ubLength_ = 0;
};

// TODO: 实现具体的 kernel 逻辑
template <typename T>
__aicore__ inline void LessEqual<T>::Init(GM_ADDR x1, GM_ADDR x2, GM_ADDR y, const LessEqualTilingData* tilingData)
{
    // TODO: 实现 Init 逻辑
    int64_t startOffset = static_cast<int64_t>(GetBlockIdx()) * tilingData->blockFactor;
    blockLength_ = tilingData->totalNum - startOffset;
    if (blockLength_ > tilingData->blockFactor) {
        blockLength_ = tilingData->blockFactor;
    }
    if (blockLength_ < 0) {
        blockLength_ = 0;
    }
    ubLength_ = tilingData->ubFactor;
    if (ubLength_ <= 0) {
        ubLength_ = BYTE_ALIGN;
    }
    if (ubLength_ > blockLength_ && blockLength_ > 0) {
        ubLength_ = blockLength_;
    }
    ubLength_ = (ubLength_ + BYTE_ALIGN - 1) / BYTE_ALIGN * BYTE_ALIGN;

    inputGMX.SetGlobalBuffer((__gm__ T*)x1 + startOffset);
    inputGMX2.SetGlobalBuffer((__gm__ T*)x2 + startOffset);
    outputGMY.SetGlobalBuffer((__gm__ uint8_t*)y + startOffset);

    uint32_t typeBytes = static_cast<uint32_t>(ubLength_ * static_cast<int64_t>(sizeof(T)));
    uint32_t boolBytes = static_cast<uint32_t>(ubLength_);
    uint32_t halfBytes = static_cast<uint32_t>(ubLength_ * 2);

    pipe.InitBuffer(inputQueueX, BUFFER_NUM, typeBytes);
    pipe.InitBuffer(inputQueueX2, BUFFER_NUM, typeBytes);
    pipe.InitBuffer(outputQueueY, BUFFER_NUM, boolBytes);
    pipe.InitBuffer(maskBuf, boolBytes);
    pipe.InitBuffer(oneBuf, halfBytes);
    pipe.InitBuffer(zeroBuf, halfBytes);
    pipe.InitBuffer(tmpBuf, halfBytes);
}

template <typename T>
__aicore__ inline void LessEqual<T>::CopyIn(int64_t progress, int64_t currentNum)
{
    // TODO: 实现 CopyIn 逻辑
    LocalTensor<T> x1Local = inputQueueX.AllocTensor<T>();
    LocalTensor<T> x2Local = inputQueueX2.AllocTensor<T>();
    DataCopy(x1Local, inputGMX[progress], static_cast<uint32_t>(currentNum));
    DataCopy(x2Local, inputGMX2[progress], static_cast<uint32_t>(currentNum));
    inputQueueX.EnQue(x1Local);
    inputQueueX2.EnQue(x2Local);
}

template <typename T>
__aicore__ inline void LessEqual<T>::Compute(int64_t currentNum)
{
    // TODO: 实现 Compute 逻辑
    LocalTensor<T> x1Local = inputQueueX.DeQue<T>();
    LocalTensor<T> x2Local = inputQueueX2.DeQue<T>();
    LocalTensor<uint8_t> outLocal = outputQueueY.AllocTensor<uint8_t>();
    LocalTensor<uint8_t> maskLocal = maskBuf.Get<uint8_t>();
    LocalTensor<half> oneLocal = oneBuf.Get<half>();
    LocalTensor<half> zeroLocal = zeroBuf.Get<half>();
    LocalTensor<half> tmpLocal = tmpBuf.Get<half>();

    uint32_t calCount = static_cast<uint32_t>((currentNum + BYTE_ALIGN - 1) / BYTE_ALIGN * BYTE_ALIGN);
    int32_t dupCount = static_cast<int32_t>(calCount);
    Duplicate(oneLocal, static_cast<half>(1.0f), dupCount);
    Duplicate(zeroLocal, static_cast<half>(0.0f), dupCount);

    Compare(maskLocal, x1Local, x2Local, CMPMODE::LE, calCount);
    Select(tmpLocal, maskLocal, oneLocal, zeroLocal, SELMODE::VSEL_TENSOR_TENSOR_MODE, calCount);
    Cast(outLocal, tmpLocal, RoundMode::CAST_ROUND, calCount);

    inputQueueX.FreeTensor(x1Local);
    inputQueueX2.FreeTensor(x2Local);
    outputQueueY.EnQue<uint8_t>(outLocal);
}

template <typename T>
__aicore__ inline void LessEqual<T>::CopyOut(int64_t progress, int64_t currentNum)
{
    // TODO: 实现 CopyOut 逻辑
    LocalTensor<uint8_t> outLocal = outputQueueY.DeQue<uint8_t>();
    DataCopy(outputGMY[progress], outLocal, static_cast<uint32_t>(currentNum));
    outputQueueY.FreeTensor(outLocal);
}

template <typename T>
__aicore__ inline void LessEqual<T>::Process()
{
    // TODO: 实现 Process 逻辑
    int64_t progress = 0;
    while (progress < blockLength_) {
        int64_t currentNum = blockLength_ - progress;
        if (currentNum > ubLength_) {
            currentNum = ubLength_;
        }
        CopyIn(progress, currentNum);
        Compute(currentNum);
        CopyOut(progress, currentNum);
        progress += currentNum;
    }
}

} // namespace NsLessEqual
#endif // LESSEQUAL_H