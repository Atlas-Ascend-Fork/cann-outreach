/*!
 * \file abs.h
 * \brief Abs 算子 kernel 类定义
 */

#ifndef ABS_H
#define ABS_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "abs_tiling_data.h"
#include "abs_tiling_key.h"

namespace NsAbs {

using namespace AscendC;

constexpr int32_t BUFFER_NUM = 2;
constexpr int64_t COPY_ALIGN_BYTES = 32;

template <typename T>
class Abs {
public:
    __aicore__ inline Abs() {};

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, const AbsTilingData* tilingData);
    __aicore__ inline void Process();

private:
    __aicore__ inline void CopyIn(int64_t progress, int64_t currentNum);
    __aicore__ inline void CopyOut(int64_t progress, int64_t currentNum);
    __aicore__ inline void Compute(int64_t currentNum);

private:
    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueueX;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outputQueueY;

    GlobalTensor<T> inputGMX;
    GlobalTensor<T> outputGMY;

    int64_t blockLength_ = 0;
    int64_t ubLength_ = 0;
    int64_t startOffset_ = 0;
};

template <typename T>
__aicore__ inline void Abs<T>::Init(GM_ADDR x, GM_ADDR y, const AbsTilingData* tilingData)
{
    int64_t coreIdx = AscendC::GetBlockIdx();
    int64_t startOffset = coreIdx * tilingData->blockFactor;
    int64_t remain = tilingData->totalNum - startOffset;
    if (remain <= 0) {
        this->blockLength_ = 0;
        this->ubLength_ = 0;
        this->startOffset_ = 0;
        return;
    }
    this->blockLength_ = (remain < tilingData->blockFactor) ? remain : tilingData->blockFactor;
    this->ubLength_ = tilingData->ubFactor;
    this->startOffset_ = startOffset;

    inputGMX.SetGlobalBuffer((__gm__ T*)x + startOffset, this->blockLength_);
    outputGMY.SetGlobalBuffer((__gm__ T*)y + startOffset, this->blockLength_);

    uint32_t ubBytes = static_cast<uint32_t>(this->ubLength_ * static_cast<int64_t>(sizeof(T)));
    ubBytes = (ubBytes + static_cast<uint32_t>(COPY_ALIGN_BYTES) - 1U) & ~(static_cast<uint32_t>(COPY_ALIGN_BYTES) - 1U);
    pipe.InitBuffer(inputQueueX, BUFFER_NUM, ubBytes);
    pipe.InitBuffer(outputQueueY, BUFFER_NUM, ubBytes);
}

template <typename T>
__aicore__ inline void Abs<T>::CopyIn(int64_t progress, int64_t currentNum)
{
    LocalTensor<T> xLocal = inputQueueX.AllocTensor<T>();
    int64_t offset = progress * this->ubLength_;
    constexpr int64_t alignElems = COPY_ALIGN_BYTES / static_cast<int64_t>(sizeof(T));
    bool aligned = ((currentNum % alignElems) == 0) && (((this->startOffset_ + offset) % alignElems) == 0);
    if (aligned) {
        DataCopy(xLocal, inputGMX[offset], static_cast<uint32_t>(currentNum));
    } else {
        uint32_t copyBytes = static_cast<uint32_t>(currentNum * static_cast<int64_t>(sizeof(T)));
        uint32_t alignedBytes = (copyBytes + COPY_ALIGN_BYTES - 1U) & ~(static_cast<uint32_t>(COPY_ALIGN_BYTES) - 1U);
        uint8_t rightPad = static_cast<uint8_t>((alignedBytes - copyBytes) / sizeof(T));
        DataCopyExtParams copyParams{1, copyBytes, 0, 0, 0};
        DataCopyPadExtParams<T> padParams{true, 0, rightPad, static_cast<T>(0.0f)};
        DataCopyPad(xLocal, inputGMX[offset], copyParams, padParams);
    }
    inputQueueX.EnQue(xLocal);
}

template <typename T>
__aicore__ inline void Abs<T>::Compute(int64_t currentNum)
{
    LocalTensor<T> xLocal = inputQueueX.DeQue<T>();
    LocalTensor<T> yLocal = outputQueueY.AllocTensor<T>();
    AscendC::Abs(yLocal, xLocal, static_cast<int32_t>(currentNum));
    PipeBarrier<PIPE_V>();
    outputQueueY.EnQue<T>(yLocal);
    inputQueueX.FreeTensor(xLocal);
}

template <typename T>
__aicore__ inline void Abs<T>::CopyOut(int64_t progress, int64_t currentNum)
{
    LocalTensor<T> yLocal = outputQueueY.DeQue<T>();
    int64_t offset = progress * this->ubLength_;
    constexpr int64_t alignElems = COPY_ALIGN_BYTES / static_cast<int64_t>(sizeof(T));
    bool aligned = ((currentNum % alignElems) == 0) && (((this->startOffset_ + offset) % alignElems) == 0);
    if (aligned) {
        DataCopy(outputGMY[offset], yLocal, static_cast<uint32_t>(currentNum));
    } else {
        uint32_t copyBytes = static_cast<uint32_t>(currentNum * static_cast<int64_t>(sizeof(T)));
        DataCopyExtParams copyParams{1, copyBytes, 0, 0, 0};
        DataCopyPad(outputGMY[offset], yLocal, copyParams);
    }
    outputQueueY.FreeTensor(yLocal);
}

template <typename T>
__aicore__ inline void Abs<T>::Process()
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

} // namespace NsAbs
#endif // ABS_H
