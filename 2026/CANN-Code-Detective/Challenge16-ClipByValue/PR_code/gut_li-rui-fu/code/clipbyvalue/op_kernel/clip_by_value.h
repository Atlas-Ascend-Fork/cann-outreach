/*!
 * \file clip_by_value.h
 * \brief ClipByValue 算子 kernel 类定义
 *
 * 逐元素计算 y = max(min(x, clip_value_max), clip_value_min)。
 * 多核切分：每个核负责连续的 blockFactor 个元素，核内按 ubFactor 循环搬运/计算。
 * 三路输入使用独立 TQue 双缓冲，使 X/Max 到达后即可启动 Min，与 Min 的搬运重叠。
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
constexpr int64_t UB_BLOCK_BYTES = 32;

template <typename T>
class ClipByValue {
public:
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

    GlobalTensor<T> inputGMX;
    GlobalTensor<T> inputGMMin;
    GlobalTensor<T> inputGMMax;
    GlobalTensor<T> outputGMY;

    int64_t blockLength_ = 0;
    int64_t ubLength_ = 0;
    int64_t coreLength_ = 0;
};

template <typename T>
__aicore__ inline void ClipByValue<T>::Init(GM_ADDR x, GM_ADDR clip_value_min, GM_ADDR clip_value_max, GM_ADDR y,
                                            const ClipByValueTilingData* tilingData)
{
    blockLength_ = tilingData->blockFactor;
    ubLength_ = tilingData->ubFactor;
    if (blockLength_ <= 0) {
        blockLength_ = 1;
    }
    if (ubLength_ <= 0) {
        ubLength_ = 1;
    }

    const int64_t gmOffset = static_cast<int64_t>(GetBlockIdx()) * blockLength_;
    const int64_t remain = tilingData->totalNum - gmOffset;
    coreLength_ = (remain > blockLength_) ? blockLength_ : ((remain > 0) ? remain : 0);

    const int64_t bufferLength = (coreLength_ > 0) ? coreLength_ : 1;
    inputGMX.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x) + gmOffset, bufferLength);
    inputGMMin.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(clip_value_min) + gmOffset, bufferLength);
    inputGMMax.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(clip_value_max) + gmOffset, bufferLength);
    outputGMY.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(y) + gmOffset, bufferLength);

    const uint32_t bufferBytes = static_cast<uint32_t>(ubLength_ * static_cast<int64_t>(sizeof(T)));
    pipe.InitBuffer(inputQueueX, BUFFER_NUM, bufferBytes);
    pipe.InitBuffer(inputQueueMin, BUFFER_NUM, bufferBytes);
    pipe.InitBuffer(inputQueueMax, BUFFER_NUM, bufferBytes);
    pipe.InitBuffer(outputQueueY, BUFFER_NUM, bufferBytes);
}

template <typename T>
__aicore__ inline void ClipByValue<T>::CopyIn(int64_t progress, int64_t currentNum)
{
    LocalTensor<T> xLocal = inputQueueX.AllocTensor<T>();
    LocalTensor<T> minLocal = inputQueueMin.AllocTensor<T>();
    LocalTensor<T> maxLocal = inputQueueMax.AllocTensor<T>();

    const int64_t offset = progress * ubLength_;
    const uint32_t byteNum = static_cast<uint32_t>(currentNum * static_cast<int64_t>(sizeof(T)));
    if (byteNum % UB_BLOCK_BYTES == 0) {
        DataCopyParams copyParams{1, static_cast<uint16_t>(byteNum / UB_BLOCK_BYTES), 0, 0};
        DataCopy(xLocal, inputGMX[offset], copyParams);
        DataCopy(maxLocal, inputGMMax[offset], copyParams);
        DataCopy(minLocal, inputGMMin[offset], copyParams);
    } else {
        DataCopyPadExtParams<T> padParams;
        DataCopyExtParams copyParams{1, byteNum, 0, 0, 0};
        DataCopyPad(xLocal, inputGMX[offset], copyParams, padParams);
        DataCopyPad(maxLocal, inputGMMax[offset], copyParams, padParams);
        DataCopyPad(minLocal, inputGMMin[offset], copyParams, padParams);
    }

    // 先入队 X/Max，使 Min 可以与 clip_value_min 的搬运重叠
    inputQueueX.EnQue(xLocal);
    inputQueueMax.EnQue(maxLocal);
    inputQueueMin.EnQue(minLocal);
}

template <typename T>
__aicore__ inline void ClipByValue<T>::Compute(int64_t currentNum)
{
    LocalTensor<T> xLocal = inputQueueX.DeQue<T>();
    LocalTensor<T> maxLocal = inputQueueMax.DeQue<T>();
    LocalTensor<T> yLocal = outputQueueY.AllocTensor<T>();

    const int32_t calCount = static_cast<int32_t>(currentNum);
    Min(yLocal, xLocal, maxLocal, calCount);

    LocalTensor<T> minLocal = inputQueueMin.DeQue<T>();
    Max(yLocal, yLocal, minLocal, calCount);

    outputQueueY.EnQue(yLocal);
    inputQueueX.FreeTensor(xLocal);
    inputQueueMin.FreeTensor(minLocal);
    inputQueueMax.FreeTensor(maxLocal);
}

template <typename T>
__aicore__ inline void ClipByValue<T>::CopyOut(int64_t progress, int64_t currentNum)
{
    LocalTensor<T> yLocal = outputQueueY.DeQue<T>();

    const int64_t offset = progress * ubLength_;
    const uint32_t byteNum = static_cast<uint32_t>(currentNum * static_cast<int64_t>(sizeof(T)));
    if (byteNum % UB_BLOCK_BYTES == 0) {
        DataCopyParams copyParams{1, static_cast<uint16_t>(byteNum / UB_BLOCK_BYTES), 0, 0};
        DataCopy(outputGMY[offset], yLocal, copyParams);
    } else {
        DataCopyExtParams copyParams{1, byteNum, 0, 0, 0};
        DataCopyPad(outputGMY[offset], yLocal, copyParams);
    }

    outputQueueY.FreeTensor(yLocal);
}

template <typename T>
__aicore__ inline void ClipByValue<T>::Process()
{
    if (coreLength_ <= 0) {
        return;
    }
    const int64_t loopCount = (coreLength_ + ubLength_ - 1) / ubLength_;
    for (int64_t i = 0; i < loopCount; ++i) {
        const int64_t currentNum = (i == loopCount - 1) ? (coreLength_ - i * ubLength_) : ubLength_;
        CopyIn(i, currentNum);
        Compute(currentNum);
        CopyOut(i, currentNum);
    }
}

} // namespace NsClipByValue
#endif // CLIPBYVALUE_H
