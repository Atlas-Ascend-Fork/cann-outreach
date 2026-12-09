/*!
 * \file clip_by_value.h
 * \brief ClipByValue 算子 kernel 类定义
 */

#ifndef CLIPBYVALUE_H
#define CLIPBYVALUE_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "clip_by_value_tiling_data.h"
#include "clip_by_value_tiling_key.h"

namespace NsClipByValue {

using namespace AscendC;

constexpr int32_t BUFFER_NUM = 2;

template <typename T>
struct TypeTrait {
    using CopyT = uint32_t;
};

template <>
struct TypeTrait<half> {
    using CopyT = uint16_t;
};

template <typename T>
class ClipByValue {
public:
    using CopyT = typename TypeTrait<T>::CopyT;
    static constexpr int64_t ELEMS_PER_BLOCK = 32 / sizeof(T);

    __aicore__ inline ClipByValue(){};

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR clip_value_min, GM_ADDR clip_value_max, GM_ADDR y, const ClipByValueTilingData* tilingData);
    __aicore__ inline void Process();

private:
    __aicore__ inline void CopyIn(int64_t progress, int64_t currentNum);
    __aicore__ inline void CopyOut(int64_t progress, int64_t currentNum);
    __aicore__ inline void Compute(int64_t currentNum);

private:
    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueueX;
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueueMin;
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueueMax;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outputQueueY;

    GlobalTensor<CopyT> inputGMX;
    GlobalTensor<CopyT> inputGMMin;
    GlobalTensor<CopyT> inputGMMax;
    GlobalTensor<CopyT> outputGMY;

    int64_t coreOffset_ = 0;
    int64_t blockLength_ = 0;
    int64_t ubLength_ = 0;
};

template <typename T>
__aicore__ inline void ClipByValue<T>::Init(GM_ADDR x, GM_ADDR clip_value_min, GM_ADDR clip_value_max, GM_ADDR y, const ClipByValueTilingData* tilingData)
{
    int64_t totalNum = tilingData->totalNum;
    int64_t blockFactor = tilingData->blockFactor;
    ubLength_ = tilingData->ubFactor;
    int64_t coreIdx = static_cast<int64_t>(AscendC::GetBlockIdx());
    if (totalNum <= 0 || blockFactor <= 0 || ubLength_ <= 0) {
        blockLength_ = 0;
        return;
    }

    coreOffset_ = blockFactor * coreIdx;
    if (coreOffset_ >= totalNum) {
        blockLength_ = 0;
        return;
    }
    int64_t remainderLength = totalNum - coreOffset_;
    blockLength_ = (remainderLength > blockFactor) ? blockFactor : remainderLength;

    inputGMX.SetGlobalBuffer((__gm__ CopyT*)x + coreOffset_, static_cast<uint32_t>(blockLength_));
    inputGMMin.SetGlobalBuffer((__gm__ CopyT*)clip_value_min + coreOffset_, static_cast<uint32_t>(blockLength_));
    inputGMMax.SetGlobalBuffer((__gm__ CopyT*)clip_value_max + coreOffset_, static_cast<uint32_t>(blockLength_));
    outputGMY.SetGlobalBuffer((__gm__ CopyT*)y + coreOffset_, static_cast<uint32_t>(blockLength_));

    uint32_t queueBytes = static_cast<uint32_t>(((ubLength_ * static_cast<int64_t>(sizeof(T)) + 31) / 32) * 32);
    pipe.InitBuffer(inputQueueX, BUFFER_NUM, queueBytes);
    pipe.InitBuffer(inputQueueMin, BUFFER_NUM, queueBytes);
    pipe.InitBuffer(inputQueueMax, BUFFER_NUM, queueBytes);
    pipe.InitBuffer(outputQueueY, BUFFER_NUM, queueBytes);
}

template <typename T>
__aicore__ inline void ClipByValue<T>::CopyIn(int64_t progress, int64_t currentNum)
{
    LocalTensor<T> xLocal = inputQueueX.AllocTensor<T>();
    LocalTensor<T> minLocal = inputQueueMin.AllocTensor<T>();
    LocalTensor<T> maxLocal = inputQueueMax.AllocTensor<T>();
    int64_t offset = progress * ubLength_;

    if ((currentNum % ELEMS_PER_BLOCK == 0) && (((coreOffset_ + offset) % ELEMS_PER_BLOCK) == 0)) {
        DataCopy(xLocal.template ReinterpretCast<CopyT>(),
                 inputGMX[static_cast<uint64_t>(offset)],
                 static_cast<uint32_t>(currentNum));
        DataCopy(minLocal.template ReinterpretCast<CopyT>(),
                 inputGMMin[static_cast<uint64_t>(offset)],
                 static_cast<uint32_t>(currentNum));
        DataCopy(maxLocal.template ReinterpretCast<CopyT>(),
                 inputGMMax[static_cast<uint64_t>(offset)],
                 static_cast<uint32_t>(currentNum));
    } else {
        int64_t aligned = ((currentNum + ELEMS_PER_BLOCK - 1) / ELEMS_PER_BLOCK) * ELEMS_PER_BLOCK;
        DataCopyExtParams copyParams{};
        copyParams.blockCount = 1;
        copyParams.blockLen = static_cast<uint32_t>(currentNum * static_cast<int64_t>(sizeof(T)));
        copyParams.srcStride = 0;
        copyParams.dstStride = 0;
        DataCopyPadExtParams<CopyT> padParams{};
        padParams.isPad = true;
        padParams.leftPadding = 0;
        padParams.rightPadding = static_cast<uint8_t>(aligned - currentNum);
        padParams.paddingValue = 0;
        DataCopyPad(xLocal.template ReinterpretCast<CopyT>(),
                    inputGMX[static_cast<uint64_t>(offset)],
                    copyParams, padParams);
        DataCopyPad(minLocal.template ReinterpretCast<CopyT>(),
                    inputGMMin[static_cast<uint64_t>(offset)],
                    copyParams, padParams);
        DataCopyPad(maxLocal.template ReinterpretCast<CopyT>(),
                    inputGMMax[static_cast<uint64_t>(offset)],
                    copyParams, padParams);
    }

    inputQueueX.EnQue(xLocal);
    inputQueueMin.EnQue(minLocal);
    inputQueueMax.EnQue(maxLocal);
}

template <typename T>
__aicore__ inline void ClipByValue<T>::Compute(int64_t currentNum)
{
    LocalTensor<T> xLocal = inputQueueX.DeQue<T>();
    LocalTensor<T> minLocal = inputQueueMin.DeQue<T>();
    LocalTensor<T> maxLocal = inputQueueMax.DeQue<T>();
    LocalTensor<T> yLocal = outputQueueY.AllocTensor<T>();

    int32_t calcCount = static_cast<int32_t>(currentNum);
    AscendC::Min(yLocal, xLocal, maxLocal, calcCount);
    AscendC::Max(yLocal, yLocal, minLocal, calcCount);

    outputQueueY.EnQue<T>(yLocal);
    inputQueueX.FreeTensor(xLocal);
    inputQueueMin.FreeTensor(minLocal);
    inputQueueMax.FreeTensor(maxLocal);
}

template <typename T>
__aicore__ inline void ClipByValue<T>::CopyOut(int64_t progress, int64_t currentNum)
{
    LocalTensor<T> yLocal = outputQueueY.DeQue<T>();
    int64_t offset = progress * ubLength_;

    if ((currentNum % ELEMS_PER_BLOCK == 0) && (((coreOffset_ + offset) % ELEMS_PER_BLOCK) == 0)) {
        DataCopy(outputGMY[static_cast<uint64_t>(offset)],
                 yLocal.template ReinterpretCast<CopyT>(),
                 static_cast<uint32_t>(currentNum));
    } else {
        DataCopyExtParams copyParams{};
        copyParams.blockCount = 1;
        copyParams.blockLen = static_cast<uint32_t>(currentNum * static_cast<int64_t>(sizeof(T)));
        copyParams.srcStride = 0;
        copyParams.dstStride = 0;
        DataCopyPad(outputGMY[static_cast<uint64_t>(offset)],
                    yLocal.template ReinterpretCast<CopyT>(),
                    copyParams);
    }

    outputQueueY.FreeTensor(yLocal);
}

template <typename T>
__aicore__ inline void ClipByValue<T>::Process()
{
    if (blockLength_ <= 0 || ubLength_ <= 0) {
        return;
    }
    int64_t loopCount = (blockLength_ + ubLength_ - 1) / ubLength_;
    for (int64_t i = 0; i < loopCount; i++) {
        int64_t currentNum = (i == (loopCount - 1)) ? (blockLength_ - ubLength_ * i) : ubLength_;
        CopyIn(i, currentNum);
        Compute(currentNum);
        CopyOut(i, currentNum);
    }
}

} // namespace NsClipByValue
#endif // CLIPBYVALUE_H