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

template <typename T>
class ClipByValue {
public:
    __aicore__ inline ClipByValue(){};

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR clip_value_min, GM_ADDR clip_value_max, GM_ADDR y, const ClipByValueTilingData* tilingData);
    __aicore__ inline void Process();

private:
    __aicore__ inline void RunOne(int64_t offset, int64_t currentNum);
    __aicore__ inline void CopyIn(int64_t offset, int64_t currentNum);
    __aicore__ inline void Compute(int64_t currentNum);
    __aicore__ inline void CopyOut(int64_t offset, int64_t currentNum);

private:
    TPipe pipe;
    TBuf<QuePosition::VECCALC> bufAll;

    GlobalTensor<T> inputGMX;
    GlobalTensor<T> inputGMMin;
    GlobalTensor<T> inputGMMax;
    GlobalTensor<T> outputGMY;

    int64_t blockLength_ = 0;
    int32_t ubLength_ = 0;
};

template <typename T>
__aicore__ inline void ClipByValue<T>::Init(GM_ADDR x, GM_ADDR clip_value_min, GM_ADDR clip_value_max, GM_ADDR y, const ClipByValueTilingData* tilingData)
{
    int64_t blockIdx = GetBlockIdx();
    int64_t blockOffset = blockIdx * tilingData->blockFactor;
    int64_t remain = tilingData->totalNum - blockOffset;
    if (remain < 0) {
        remain = 0;
    }
    int64_t blockFactor = tilingData->blockFactor;
    blockLength_ = remain < blockFactor ? remain : blockFactor;
    ubLength_ = tilingData->ubFactor;
    const int64_t alignElements = 32 / sizeof(T);
    if (ubLength_ <= 0) {
        ubLength_ = static_cast<int32_t>(alignElements);
    }
    ubLength_ = static_cast<int32_t>((ubLength_ + alignElements - 1) / alignElements * alignElements);

    if (blockLength_ > 0) {
        inputGMX.SetGlobalBuffer((__gm__ T*)x + blockOffset);
        inputGMMin.SetGlobalBuffer((__gm__ T*)clip_value_min + blockOffset);
        inputGMMax.SetGlobalBuffer((__gm__ T*)clip_value_max + blockOffset);
        outputGMY.SetGlobalBuffer((__gm__ T*)y + blockOffset);
        inputGMX.template SetL2CacheHint<CacheRwMode::READ>(CacheMode::CACHE_MODE_PERSISTENT);
        inputGMMin.template SetL2CacheHint<CacheRwMode::READ>(CacheMode::CACHE_MODE_PERSISTENT);
        inputGMMax.template SetL2CacheHint<CacheRwMode::READ>(CacheMode::CACHE_MODE_PERSISTENT);
        outputGMY.template SetL2CacheHint<CacheRwMode::WRITE>(CacheMode::CACHE_MODE_PERSISTENT);

        pipe.InitBuffer(bufAll, static_cast<uint32_t>(3) * ubLength_ * sizeof(T));
    }
}

template <typename T>
__aicore__ inline void ClipByValue<T>::CopyIn(int64_t offset, int64_t currentNum)
{
    LocalTensor<T> allLocal = bufAll.Get<T>();
    LocalTensor<T> xLocal = allLocal;
    LocalTensor<T> minLocal = allLocal[ubLength_];
    LocalTensor<T> maxLocal = allLocal[2 * ubLength_];

    uint32_t count = static_cast<uint32_t>(currentNum);
    int64_t alignElements = 32 / sizeof(T);
    if (currentNum % alignElements == 0) {
        DataCopy(xLocal, inputGMX[offset], count);
        DataCopy(maxLocal, inputGMMax[offset], count);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        DataCopy(minLocal, inputGMMin[offset], count);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID1);
    } else {
        uint32_t blockLen = static_cast<uint32_t>(currentNum * sizeof(T));
        DataCopyExtParams copyParams(1, blockLen, 0, 0, 0);
        DataCopyPadExtParams<T> padParams;
        DataCopyPad(xLocal, inputGMX[offset], copyParams, padParams);
        DataCopyPad(maxLocal, inputGMMax[offset], copyParams, padParams);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        DataCopyPad(minLocal, inputGMMin[offset], copyParams, padParams);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID1);
    }
}

template <typename T>
__aicore__ inline void ClipByValue<T>::Compute(int64_t currentNum)
{
    LocalTensor<T> allLocal = bufAll.Get<T>();
    LocalTensor<T> xLocal = allLocal;
    LocalTensor<T> minLocal = allLocal[ubLength_];
    LocalTensor<T> maxLocal = allLocal[2 * ubLength_];

    int32_t count = static_cast<int32_t>(currentNum);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    Min(xLocal, xLocal, maxLocal, count);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);
    Max(xLocal, xLocal, minLocal, count);
}

template <typename T>
__aicore__ inline void ClipByValue<T>::CopyOut(int64_t offset, int64_t currentNum)
{
    LocalTensor<T> allLocal = bufAll.Get<T>();

    uint32_t count = static_cast<uint32_t>(currentNum);
    int64_t alignElements = 32 / sizeof(T);
    if (currentNum % alignElements == 0) {
        DataCopy(outputGMY[offset], allLocal, count);
    } else {
        uint32_t blockLen = static_cast<uint32_t>(currentNum * sizeof(T));
        DataCopyExtParams copyParams(1, blockLen, 0, 0, 0);
        DataCopyPad(outputGMY[offset], allLocal, copyParams);
    }
}

template <typename T>
__aicore__ inline void ClipByValue<T>::RunOne(int64_t offset, int64_t currentNum)
{
    CopyIn(offset, currentNum);
    Compute(currentNum);
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    CopyOut(offset, currentNum);
}

template <typename T>
__aicore__ inline void ClipByValue<T>::Process()
{
    if (blockLength_ <= 0) {
        return;
    }
    if (blockLength_ <= ubLength_) {
        RunOne(0, blockLength_);
        return;
    }
    int64_t loopCount = (blockLength_ + ubLength_ - 1) / ubLength_;
    for (int64_t i = 0; i < loopCount; i++) {
        int64_t offset = i * ubLength_;
        int64_t currentNum = ubLength_;
        if (offset + currentNum > blockLength_) {
            currentNum = blockLength_ - offset;
        }
        RunOne(offset, currentNum);
        if (i + 1 < loopCount) {
            SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
            WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
        }
    }
}

} // namespace NsClipByValue
#endif // CLIPBYVALUE_H
