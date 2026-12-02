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
constexpr int64_t COPY_ALIGN_BYTES = 32;
constexpr int64_t COMPARE_ALIGN_BYTES = 256;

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

private:
    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueueX1;
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueueX2;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outputQueueY;

    TBuf<TPosition::VECCALC> maskBuf;
    TBuf<TPosition::VECCALC> trueBuf;
    TBuf<TPosition::VECCALC> falseBuf;
    TBuf<TPosition::VECCALC> selBuf;
    TBuf<TPosition::VECCALC> halfBuf;

    GlobalTensor<T> x1GM;
    GlobalTensor<T> x2GM;
    GlobalTensor<uint8_t> outputGMY;

    int64_t blockLength_ = 0;
    int64_t ubLength_ = 0;
};

template <typename T>
__aicore__ inline void LessEqual<T>::Init(GM_ADDR x1, GM_ADDR x2, GM_ADDR y, const LessEqualTilingData* tilingData)
{
    int64_t coreIdx = AscendC::GetBlockIdx();
    int64_t startOffset = coreIdx * tilingData->blockFactor;
    int64_t remain = tilingData->totalNum - startOffset;
    if (remain <= 0) {
        this->blockLength_ = 0;
        this->ubLength_ = 0;
        return;
    }
    this->blockLength_ = (remain < tilingData->blockFactor) ? remain : tilingData->blockFactor;
    this->ubLength_ = tilingData->ubFactor;

    x1GM.SetGlobalBuffer((__gm__ T*)x1 + startOffset, this->blockLength_);
    x2GM.SetGlobalBuffer((__gm__ T*)x2 + startOffset, this->blockLength_);
    outputGMY.SetGlobalBuffer((__gm__ uint8_t*)y + startOffset, this->blockLength_);

    constexpr int64_t cmpAlign = COMPARE_ALIGN_BYTES / static_cast<int64_t>(sizeof(T));
    int64_t allocElems = ((this->ubLength_ + cmpAlign - 1) / cmpAlign) * cmpAlign;
    uint32_t inTileBytes = static_cast<uint32_t>(allocElems * static_cast<int64_t>(sizeof(T)));
    uint32_t outTileBytes = static_cast<uint32_t>(allocElems * static_cast<int64_t>(sizeof(uint8_t)));
    uint32_t maskBytes = static_cast<uint32_t>((((allocElems + 7) / 8 + 31) / 32) * 32);

    pipe.InitBuffer(inputQueueX1, BUFFER_NUM, inTileBytes);
    pipe.InitBuffer(inputQueueX2, BUFFER_NUM, inTileBytes);
    pipe.InitBuffer(outputQueueY, BUFFER_NUM, outTileBytes);

    pipe.InitBuffer(maskBuf, maskBytes);
    pipe.InitBuffer(trueBuf, inTileBytes);
    pipe.InitBuffer(falseBuf, inTileBytes);
    pipe.InitBuffer(selBuf, inTileBytes);
    if constexpr (sizeof(T) == 4) {
        pipe.InitBuffer(halfBuf, static_cast<uint32_t>(allocElems * static_cast<int64_t>(sizeof(half))));
    }
}

template <typename T>
__aicore__ inline void LessEqual<T>::CopyIn(int64_t progress, int64_t currentNum)
{
    LocalTensor<T> x1Local = inputQueueX1.AllocTensor<T>();
    LocalTensor<T> x2Local = inputQueueX2.AllocTensor<T>();

    int64_t offset = progress * this->ubLength_;
    constexpr int64_t alignElems = COPY_ALIGN_BYTES / static_cast<int64_t>(sizeof(T));
    if ((currentNum % alignElems) == 0) {
        DataCopy(x1Local, x1GM[offset], static_cast<uint32_t>(currentNum));
        DataCopy(x2Local, x2GM[offset], static_cast<uint32_t>(currentNum));
    } else {
        uint32_t copyBytes = static_cast<uint32_t>(currentNum * static_cast<int64_t>(sizeof(T)));
        uint32_t alignedBytes = (copyBytes + COPY_ALIGN_BYTES - 1U) & ~(static_cast<uint32_t>(COPY_ALIGN_BYTES) - 1U);
        uint8_t rightPad = static_cast<uint8_t>((alignedBytes - copyBytes) / sizeof(T));
        DataCopyExtParams copyParams{1, copyBytes, 0, 0, 0};
        DataCopyPadExtParams<T> padParams{true, 0, rightPad, static_cast<T>(0.0f)};
        DataCopyPad(x1Local, x1GM[offset], copyParams, padParams);
        DataCopyPad(x2Local, x2GM[offset], copyParams, padParams);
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
    LocalTensor<T> selLocal = selBuf.Get<T>();

    constexpr int64_t cmpAlign = COMPARE_ALIGN_BYTES / static_cast<int64_t>(sizeof(T));
    constexpr int64_t copyAlign = COPY_ALIGN_BYTES / static_cast<int64_t>(sizeof(T));
    int64_t calcNum64 = ((currentNum + cmpAlign - 1) / cmpAlign) * cmpAlign;
    int32_t calcNum = static_cast<int32_t>(calcNum64);

    PipeBarrier<PIPE_V>();
    // 尾块若未达 256B 对齐，先将 32B 拷贝对齐尾之后的扩展区清零，避免 Compare 触碰未初始化 NaN 陷阱
    int64_t copiedAligned = ((currentNum + copyAlign - 1) / copyAlign) * copyAlign;
    if (copiedAligned < calcNum64) {
        int32_t padCount = static_cast<int32_t>(calcNum64 - copiedAligned);
        Duplicate<T>(x1Local[copiedAligned], static_cast<T>(0.0f), padCount);
        Duplicate<T>(x2Local[copiedAligned], static_cast<T>(0.0f), padCount);
        PipeBarrier<PIPE_V>();
    }

    // 严格避开 8-bit Duplicate：使用输入类型 T（float/half）构造真/假向量后经 Cast 转 uint8_t
    Duplicate<T>(trueLocal, static_cast<T>(1.0f), calcNum);
    Duplicate<T>(falseLocal, static_cast<T>(0.0f), calcNum);
    Compare(maskLocal, x1Local, x2Local, CMPMODE::LE, calcNum);
    PipeBarrier<PIPE_V>();

    Select(selLocal, maskLocal, trueLocal, falseLocal, SELMODE::VSEL_TENSOR_TENSOR_MODE, calcNum);
    PipeBarrier<PIPE_V>();

    if constexpr (sizeof(T) == 4) {
        // Ascend 910B 禁止 float->half 使用 CAST_NONE，需使用 CAST_RINT/CAST_ROUND
        LocalTensor<half> halfLocal = halfBuf.Get<half>();
        Cast(halfLocal, selLocal, RoundMode::CAST_RINT, calcNum);
        PipeBarrier<PIPE_V>();
        Cast(yLocal, halfLocal, RoundMode::CAST_RINT, calcNum);
        PipeBarrier<PIPE_V>();
    } else {
        Cast(yLocal, selLocal, RoundMode::CAST_RINT, calcNum);
        PipeBarrier<PIPE_V>();
    }

    outputQueueY.EnQue<uint8_t>(yLocal);
    inputQueueX1.FreeTensor(x1Local);
    inputQueueX2.FreeTensor(x2Local);
}

template <typename T>
__aicore__ inline void LessEqual<T>::CopyOut(int64_t progress, int64_t currentNum)
{
    LocalTensor<uint8_t> yLocal = outputQueueY.DeQue<uint8_t>();
    int64_t offset = progress * this->ubLength_;
    if ((currentNum % COPY_ALIGN_BYTES) == 0) {
        DataCopy(outputGMY[offset], yLocal, static_cast<uint32_t>(currentNum));
    } else {
        uint32_t copyBytes = static_cast<uint32_t>(currentNum);
        DataCopyExtParams copyParams{1, copyBytes, 0, 0, 0};
        DataCopyPad(outputGMY[offset], yLocal, copyParams);
    }
    outputQueueY.FreeTensor(yLocal);
}

template <typename T>
__aicore__ inline void LessEqual<T>::Process()
{
    if (this->blockLength_ <= 0 || this->ubLength_ <= 0) {
        return;
    }
    int64_t loopCount = (this->blockLength_ + this->ubLength_ - 1) / this->ubLength_;
    for (int64_t i = 0; i < loopCount; i++) {
        int64_t remain = this->blockLength_ - i * this->ubLength_;
        int64_t currentNum = (remain < this->ubLength_) ? remain : this->ubLength_;
        CopyIn(i, currentNum);
        Compute(currentNum);
        CopyOut(i, currentNum);
    }
}

} // namespace NsLessEqual
#endif // LESSEQUAL_H
