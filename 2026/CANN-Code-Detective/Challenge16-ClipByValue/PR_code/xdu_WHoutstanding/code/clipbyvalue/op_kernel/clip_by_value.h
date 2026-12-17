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
    __aicore__ inline void CopyIn(int64_t offset, uint32_t count);
    __aicore__ inline void CopyOut(int64_t offset, uint32_t count);
    __aicore__ inline void Compute(uint32_t count);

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
};

template <typename T>
__aicore__ inline void ClipByValue<T>::Init(GM_ADDR x, GM_ADDR clip_value_min, GM_ADDR clip_value_max, GM_ADDR y, const ClipByValueTilingData* tilingData)
{
    const int64_t start = GetBlockIdx() * tilingData->blockFactor;
    const int64_t remaining = tilingData->totalNum - start;
    blockLength_ = remaining < tilingData->blockFactor ? remaining : tilingData->blockFactor;
    ubLength_ = tilingData->ubFactor;
    if (blockLength_ <= 0) {
        return;
    }
    inputGMX.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x) + start, blockLength_);
    inputGMMin.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(clip_value_min) + start, blockLength_);
    inputGMMax.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(clip_value_max) + start, blockLength_);
    outputGMY.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(y) + start, blockLength_);

    const uint32_t tileBytes = static_cast<uint32_t>(ubLength_ * sizeof(T));
    pipe.InitBuffer(inputQueueX, BUFFER_NUM, tileBytes);
    pipe.InitBuffer(inputQueueMin, BUFFER_NUM, tileBytes);
    pipe.InitBuffer(inputQueueMax, BUFFER_NUM, tileBytes);
    pipe.InitBuffer(outputQueueY, BUFFER_NUM, tileBytes);
}

template <typename T>
__aicore__ inline void ClipByValue<T>::CopyIn(int64_t offset, uint32_t count)
{
    auto x = inputQueueX.AllocTensor<T>();
    auto lower = inputQueueMin.AllocTensor<T>();
    auto upper = inputQueueMax.AllocTensor<T>();
    DataCopyExtParams copy{1, static_cast<uint32_t>(count * sizeof(T)), 0, 0, 0};
    DataCopyPadExtParams<T> pad{false, 0, 0, 0};
    DataCopyPad(x, inputGMX[offset], copy, pad);
    DataCopyPad(lower, inputGMMin[offset], copy, pad);
    DataCopyPad(upper, inputGMMax[offset], copy, pad);
    inputQueueX.EnQue(x);
    inputQueueMin.EnQue(lower);
    inputQueueMax.EnQue(upper);
}

template <typename T>
__aicore__ inline void ClipByValue<T>::Compute(uint32_t count)
{
    auto x = inputQueueX.DeQue<T>();
    auto lower = inputQueueMin.DeQue<T>();
    auto upper = inputQueueMax.DeQue<T>();
    auto y = outputQueueY.AllocTensor<T>();
    Min(y, x, upper, count);
    PipeBarrier<PIPE_V>();
    Max(y, y, lower, count);
    outputQueueY.EnQue(y);
    inputQueueX.FreeTensor(x);
    inputQueueMin.FreeTensor(lower);
    inputQueueMax.FreeTensor(upper);
}

template <typename T>
__aicore__ inline void ClipByValue<T>::CopyOut(int64_t offset, uint32_t count)
{
    auto y = outputQueueY.DeQue<T>();
    DataCopyExtParams copy{1, static_cast<uint32_t>(count * sizeof(T)), 0, 0, 0};
    DataCopyPad(outputGMY[offset], y, copy);
    outputQueueY.FreeTensor(y);
}

template <typename T>
__aicore__ inline void ClipByValue<T>::Process()
{
    for (int64_t offset = 0; offset < blockLength_; offset += ubLength_) {
        const int64_t remaining = blockLength_ - offset;
        const uint32_t count = static_cast<uint32_t>(remaining < ubLength_ ? remaining : ubLength_);
        CopyIn(offset, count);
        Compute(count);
        CopyOut(offset, count);
    }
}

} // namespace NsClipByValue
#endif // CLIPBYVALUE_H
