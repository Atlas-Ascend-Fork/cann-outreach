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
constexpr int64_t VEC_ALIGN_BYTES = 256;
constexpr int64_t BLOCK_ALIGN_BYTES = 32;

template <typename T>
class LessEqual {
public:
    __aicore__ inline LessEqual() {}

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

    TBuf<QuePosition::VECCALC> maskBuf;
    TBuf<QuePosition::VECCALC> trueBuf;
    TBuf<QuePosition::VECCALC> falseBuf;

    GlobalTensor<T> inputGMX1;
    GlobalTensor<T> inputGMX2;
    GlobalTensor<uint8_t> outputGMY;

    int64_t blockLength_ = 0;
    int64_t ubLength_ = 0;
    int64_t ubAllocLength_ = 0;
};

template <typename T>
__aicore__ inline void LessEqual<T>::Init(GM_ADDR x1, GM_ADDR x2, GM_ADDR y, const LessEqualTilingData* tilingData)
{
    int64_t blockIdx = GetBlockIdx();
    int64_t totalNum = tilingData->totalNum;
    int64_t blockFactor = tilingData->blockFactor;
    int64_t offset = blockIdx * blockFactor;

    if (offset >= totalNum || tilingData->ubFactor <= 0) {
        blockLength_ = 0;
        ubLength_ = 0;
        ubAllocLength_ = 0;
        return;
    }

    int64_t remain = totalNum - offset;
    blockLength_ = (remain < blockFactor) ? remain : blockFactor;
    ubLength_ = tilingData->ubFactor;

    constexpr int64_t repeatElems = VEC_ALIGN_BYTES / sizeof(T);
    ubAllocLength_ = ((ubLength_ + repeatElems - 1) / repeatElems) * repeatElems;

    inputGMX1.SetGlobalBuffer((__gm__ T*)x1 + offset, blockLength_);
    inputGMX2.SetGlobalBuffer((__gm__ T*)x2 + offset, blockLength_);
    outputGMY.SetGlobalBuffer((__gm__ uint8_t*)y + offset, blockLength_);

    pipe.InitBuffer(inputQueueX1, BUFFER_NUM, ubAllocLength_ * sizeof(T));
    pipe.InitBuffer(inputQueueX2, BUFFER_NUM, ubAllocLength_ * sizeof(T));
    pipe.InitBuffer(outputQueueY, BUFFER_NUM, ubAllocLength_ * sizeof(uint8_t));

    pipe.InitBuffer(maskBuf, ubAllocLength_ * sizeof(uint8_t));
    pipe.InitBuffer(trueBuf, ubAllocLength_ * sizeof(T));
    pipe.InitBuffer(falseBuf, ubAllocLength_ * sizeof(T));

    LocalTensor<T> trueLocal = trueBuf.Get<T>();
    LocalTensor<T> falseLocal = falseBuf.Get<T>();
    Duplicate(trueLocal, static_cast<T>(1.0f), static_cast<int32_t>(ubAllocLength_));
    Duplicate(falseLocal, static_cast<T>(0.0f), static_cast<int32_t>(ubAllocLength_));
}

template <typename T>
__aicore__ inline void LessEqual<T>::CopyIn(int64_t progress, int64_t currentNum)
{
    LocalTensor<T> x1Local = inputQueueX1.AllocTensor<T>();
    LocalTensor<T> x2Local = inputQueueX2.AllocTensor<T>();
    int64_t gmOffset = progress * ubLength_;
    uint32_t copyBytes = static_cast<uint32_t>(currentNum * sizeof(T));
    if (copyBytes % BLOCK_ALIGN_BYTES == 0) {
        DataCopy(x1Local, inputGMX1[gmOffset], static_cast<uint32_t>(currentNum));
        DataCopy(x2Local, inputGMX2[gmOffset], static_cast<uint32_t>(currentNum));
    } else {
        uint32_t alignedBytes = ((copyBytes + BLOCK_ALIGN_BYTES - 1) / BLOCK_ALIGN_BYTES) * BLOCK_ALIGN_BYTES;
        uint8_t rightPadElems = static_cast<uint8_t>((alignedBytes - copyBytes) / sizeof(T));
        DataCopyExtParams copyParams{1, copyBytes, 0, 0, 0};
        DataCopyPadExtParams<T> padParams{true, 0, rightPadElems, static_cast<T>(0.0f)};
        DataCopyPad(x1Local, inputGMX1[gmOffset], copyParams, padParams);
        DataCopyPad(x2Local, inputGMX2[gmOffset], copyParams, padParams);
    }
    inputQueueX1.EnQue(x1Local);
    inputQueueX2.EnQue(x2Local);
}

template <typename T>
__aicore__ inline void LessEqual<T>::Compute(int64_t currentNum)
{
    LocalTensor<T> x1Local = inputQueueX1.DeQue<T>();
    LocalTensor<T> x2Local = inputQueueX2.DeQue<T>();
    LocalTensor<uint8_t> yLocal = outputQueueY.AllocTensor<uint8_t>();

    LocalTensor<uint8_t> maskLocal = maskBuf.Get<uint8_t>();
    LocalTensor<T> trueLocal = trueBuf.Get<T>();
    LocalTensor<T> falseLocal = falseBuf.Get<T>();

    constexpr int64_t repeatElems = VEC_ALIGN_BYTES / sizeof(T);
    uint32_t calCount = static_cast<uint32_t>(((currentNum + repeatElems - 1) / repeatElems) * repeatElems);

    if (currentNum < static_cast<int64_t>(calCount)) {
        for (int64_t idx = currentNum; idx < static_cast<int64_t>(calCount); ++idx) {
            x1Local.SetValue(idx, static_cast<T>(0.0f));
            x2Local.SetValue(idx, static_cast<T>(0.0f));
        }
        PipeBarrier<PIPE_ALL>();
    }

    Compare(maskLocal, x1Local, x2Local, CMPMODE::LE, calCount);
    Select(x1Local, maskLocal, trueLocal, falseLocal, SELMODE::VSEL_TENSOR_TENSOR_MODE, calCount);

    if constexpr (sizeof(T) == sizeof(float)) {
        LocalTensor<half> tmpHalf = x2Local.template ReinterpretCast<half>();
        Cast(tmpHalf, x1Local, RoundMode::CAST_RINT, calCount);
        Cast(yLocal, tmpHalf, RoundMode::CAST_TRUNC, calCount);
    } else {
        Cast(yLocal, x1Local, RoundMode::CAST_TRUNC, calCount);
    }

    outputQueueY.EnQue<uint8_t>(yLocal);
    inputQueueX1.FreeTensor(x1Local);
    inputQueueX2.FreeTensor(x2Local);
}

template <typename T>
__aicore__ inline void LessEqual<T>::CopyOut(int64_t progress, int64_t currentNum)
{
    LocalTensor<uint8_t> yLocal = outputQueueY.DeQue<uint8_t>();
    int64_t gmOffset = progress * ubLength_;
    uint32_t copyBytes = static_cast<uint32_t>(currentNum * sizeof(uint8_t));
    if (copyBytes % BLOCK_ALIGN_BYTES == 0) {
        DataCopy(outputGMY[gmOffset], yLocal, static_cast<uint32_t>(currentNum));
    } else {
        DataCopyExtParams copyParams{1, copyBytes, 0, 0, 0};
        DataCopyPad(outputGMY[gmOffset], yLocal, copyParams);
    }
    outputQueueY.FreeTensor(yLocal);
}

template <typename T>
__aicore__ inline void LessEqual<T>::Process()
{
    if (blockLength_ <= 0 || ubLength_ <= 0) {
        return;
    }
    int64_t loopCount = (blockLength_ + ubLength_ - 1) / ubLength_;
    for (int64_t i = 0; i < loopCount; ++i) {
        int64_t currentNum = ubLength_;
        if (i == loopCount - 1) {
            currentNum = blockLength_ - i * ubLength_;
        }
        CopyIn(i, currentNum);
        Compute(currentNum);
        CopyOut(i, currentNum);
    }
}

} // namespace NsLessEqual
#endif // LESSEQUAL_H
