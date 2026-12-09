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
constexpr int32_t UB_ALIGN_BYTES = 32;

template <typename T>
class ClipByValue {
public:
    __aicore__ inline ClipByValue(){};

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR clip_value_min, GM_ADDR clip_value_max, GM_ADDR y, const ClipByValueTilingData* tilingData);
    __aicore__ inline void Process();

private:
    __aicore__ inline void ReadScalarValue();
    __aicore__ inline void CopyIn(int64_t progress, int64_t currentNum);
    __aicore__ inline void CopyOut(int64_t progress, int64_t currentNum);
    __aicore__ inline void Compute(int64_t currentNum);

private:
    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueueX;
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueueMin;
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueueMax;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outputQueueY;
    TBuf<TPosition::VECCALC> scalarBuf;

    GlobalTensor<T> inputGMX;
    GlobalTensor<T> minGM;
    GlobalTensor<T> maxGM;
    GlobalTensor<T> outputGMY;

    int64_t blockLength_ = 0;
    int64_t blockOffset_ = 0;
    int64_t ubLength_ = 0;
    bool minScalar_ = false;
    bool maxScalar_ = false;
    T scalarMin_ = static_cast<T>(0);
    T scalarMax_ = static_cast<T>(0);
};

template <typename T>
__aicore__ inline void ClipByValue<T>::ReadScalarValue()
{
    // 同一个 32B 对齐块内取两个 32B 对齐的区域分别存放 min/max 标量
    LocalTensor<T> minTensor = scalarBuf.GetWithOffset<T>(1, 0);
    LocalTensor<T> maxTensor = scalarBuf.GetWithOffset<T>(1, UB_ALIGN_BYTES);
    const DataCopyExtParams copyParams{1, static_cast<uint32_t>(sizeof(T)), 0, 0, 0};
    const DataCopyPadExtParams<T> padParams{false, 0, 0, static_cast<T>(0)};

    if (minScalar_) {
        DataCopyPad(minTensor, minGM[0], copyParams, padParams);
    }
    if (maxScalar_) {
        DataCopyPad(maxTensor, maxGM[0], copyParams, padParams);
    }

    event_t eventId = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE2_S));
    SetFlag<HardEvent::MTE2_S>(eventId);
    WaitFlag<HardEvent::MTE2_S>(eventId);

    if (minScalar_) {
        scalarMin_ = minTensor.GetValue(0);
    }
    if (maxScalar_) {
        scalarMax_ = maxTensor.GetValue(0);
    }
}

template <typename T>
__aicore__ inline void ClipByValue<T>::Init(GM_ADDR x, GM_ADDR clip_value_min, GM_ADDR clip_value_max, GM_ADDR y, const ClipByValueTilingData* tilingData)
{
    const int64_t totalNum = tilingData->totalNum;
    int64_t blockFactor = tilingData->blockFactor;
    // ubFactor 低 2 位为标量广播标志（bit0: min, bit1: max），其余位为实际分块长度
    const int64_t ubFactorRaw = tilingData->ubFactor;
    minScalar_ = ((ubFactorRaw & 1) != 0);
    maxScalar_ = ((ubFactorRaw & 2) != 0);
    ubLength_ = ubFactorRaw & ~static_cast<int64_t>(3);

    inputGMX.SetGlobalBuffer((__gm__ T*)x, totalNum);
    minGM.SetGlobalBuffer((__gm__ T*)clip_value_min, minScalar_ ? 1 : totalNum);
    maxGM.SetGlobalBuffer((__gm__ T*)clip_value_max, maxScalar_ ? 1 : totalNum);
    outputGMY.SetGlobalBuffer((__gm__ T*)y, totalNum);

    const int64_t blockIdx = GetBlockIdx();
    const int64_t blockNum = GetBlockNum();
    if (blockFactor <= 0) {
        blockFactor = totalNum;
    }
    blockOffset_ = blockIdx * blockFactor;
    blockLength_ = (blockIdx == blockNum - 1) ? (totalNum - blockFactor * (blockNum - 1)) : blockFactor;
    if (blockLength_ < 0) {
        blockLength_ = 0;
    }
    if (ubLength_ <= 0) {
        ubLength_ = (blockLength_ > 0) ? blockLength_ : 1;
    }
    // 防御性限制：单次 UB 循环长度不能超过 UB 可容纳的分块大小
    // （与 host tiling 的预留算法一致；异常大的 ubFactor 也会被收敛，避免 UB 越界）
    constexpr int64_t kUbTotalBytes = 192 * 1024;
    constexpr int64_t kUbReservedBytes = 4096;
    constexpr int64_t kBufferCount = 4 * BUFFER_NUM;
    const int64_t maxUbElems = (kUbTotalBytes - kUbReservedBytes) / (kBufferCount * static_cast<int64_t>(sizeof(T)));
    if (ubLength_ > maxUbElems) {
        ubLength_ = maxUbElems;
    }

    uint32_t bufferSize = static_cast<uint32_t>(ubLength_ * sizeof(T));
    bufferSize = static_cast<uint32_t>((bufferSize + UB_ALIGN_BYTES - 1) / UB_ALIGN_BYTES * UB_ALIGN_BYTES);
    pipe.InitBuffer(inputQueueX, BUFFER_NUM, bufferSize);
    pipe.InitBuffer(inputQueueMin, BUFFER_NUM, bufferSize);
    pipe.InitBuffer(inputQueueMax, BUFFER_NUM, bufferSize);
    pipe.InitBuffer(outputQueueY, BUFFER_NUM, bufferSize);
    pipe.InitBuffer(scalarBuf, UB_ALIGN_BYTES * 2);

    if (minScalar_ || maxScalar_) {
        ReadScalarValue();
    }
}

template <typename T>
__aicore__ inline void ClipByValue<T>::CopyIn(int64_t progress, int64_t currentNum)
{
    const int64_t offset = blockOffset_ + progress * ubLength_;
    const DataCopyExtParams copyParams{1, static_cast<uint32_t>(currentNum * sizeof(T)), 0, 0, 0};
    const DataCopyPadExtParams<T> padParams{false, 0, 0, static_cast<T>(0)};

    LocalTensor<T> xLocal = inputQueueX.AllocTensor<T>();
    DataCopyPad(xLocal, inputGMX[offset], copyParams, padParams);
    inputQueueX.EnQue<T>(xLocal);

    if (!maxScalar_) {
        LocalTensor<T> maxLocal = inputQueueMax.AllocTensor<T>();
        DataCopyPad(maxLocal, maxGM[offset], copyParams, padParams);
        inputQueueMax.EnQue<T>(maxLocal);
    }
    if (!minScalar_) {
        LocalTensor<T> minLocal = inputQueueMin.AllocTensor<T>();
        DataCopyPad(minLocal, minGM[offset], copyParams, padParams);
        inputQueueMin.EnQue<T>(minLocal);
    }
}

template <typename T>
__aicore__ inline void ClipByValue<T>::Compute(int64_t currentNum)
{
    const int32_t calCount = static_cast<int32_t>(currentNum);
    LocalTensor<T> xLocal = inputQueueX.DeQue<T>();
    LocalTensor<T> yLocal = outputQueueY.AllocTensor<T>();

    // y = min(x, clip_value_max)
    if (maxScalar_) {
        Mins(yLocal, xLocal, scalarMax_, calCount);
    } else {
        LocalTensor<T> maxLocal = inputQueueMax.DeQue<T>();
        Min(yLocal, xLocal, maxLocal, calCount);
        inputQueueMax.FreeTensor(maxLocal);
    }
    // y = max(y, clip_value_min)
    if (minScalar_) {
        Maxs(yLocal, yLocal, scalarMin_, calCount);
    } else {
        LocalTensor<T> minLocal = inputQueueMin.DeQue<T>();
        Max(yLocal, yLocal, minLocal, calCount);
        inputQueueMin.FreeTensor(minLocal);
    }

    outputQueueY.EnQue<T>(yLocal);
    inputQueueX.FreeTensor(xLocal);
}

template <typename T>
__aicore__ inline void ClipByValue<T>::CopyOut(int64_t progress, int64_t currentNum)
{
    const int64_t offset = blockOffset_ + progress * ubLength_;
    LocalTensor<T> yLocal = outputQueueY.DeQue<T>();
    const DataCopyExtParams copyParams{1, static_cast<uint32_t>(currentNum * sizeof(T)), 0, 0, 0};
    DataCopyPad(outputGMY[offset], yLocal, copyParams);
    outputQueueY.FreeTensor(yLocal);
}

template <typename T>
__aicore__ inline void ClipByValue<T>::Process()
{
    if (blockLength_ <= 0) {
        return;
    }
    const int64_t loopCount = (blockLength_ + ubLength_ - 1) / ubLength_;
    for (int64_t i = 0; i < loopCount; i++) {
        const int64_t currentNum = (i == loopCount - 1) ? (blockLength_ - ubLength_ * i) : ubLength_;
        CopyIn(i, currentNum);
        Compute(currentNum);
        CopyOut(i, currentNum);
    }
}

} // namespace NsClipByValue
#endif // CLIPBYVALUE_H