/*!
 * \file clip_by_value.h
 * \brief 三输入逐元素裁剪，核间分片与核内尾块均保留有效长度。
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
class ClipByValue {
public:
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR lower, GM_ADDR upper, GM_ADDR y,
                               const ClipByValueTilingData* tilingData);
    __aicore__ inline void Process();
private:
    __aicore__ inline void CopyIn(int64_t offset, int64_t count);
    __aicore__ inline void Compute(int64_t count);
    __aicore__ inline void CopyOut(int64_t offset, int64_t count);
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
__aicore__ inline void ClipByValue<T>::Init(GM_ADDR x, GM_ADDR lower, GM_ADDR upper,
                                         GM_ADDR y, const ClipByValueTilingData* data)
{
    const int64_t offset = static_cast<int64_t>(GetBlockIdx()) * data->blockFactor;
    if (offset >= data->totalNum) {
        return;
    }
    blockLength_ = data->totalNum - offset;
    if (blockLength_ > data->blockFactor) {
        blockLength_ = data->blockFactor;
    }
    ubLength_ = data->ubFactor;
    inputGMX.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x) + offset, blockLength_);
    inputGMMin.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(lower) + offset, blockLength_);
    inputGMMax.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(upper) + offset, blockLength_);
    outputGMY.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(y) + offset, blockLength_);
    pipe.InitBuffer(inputQueueX, BUFFER_NUM, ubLength_ * sizeof(T));
    pipe.InitBuffer(inputQueueMin, BUFFER_NUM, ubLength_ * sizeof(T));
    pipe.InitBuffer(inputQueueMax, BUFFER_NUM, ubLength_ * sizeof(T));
    pipe.InitBuffer(outputQueueY, BUFFER_NUM, ubLength_ * sizeof(T));
}

template <typename T>
__aicore__ inline void ClipByValue<T>::CopyIn(int64_t offset, int64_t count)
{
    auto x = inputQueueX.AllocTensor<T>();
    auto lower = inputQueueMin.AllocTensor<T>();
    auto upper = inputQueueMax.AllocTensor<T>();
    const uint8_t padding = (32 / sizeof(T) - count % (32 / sizeof(T))) % (32 / sizeof(T));
    DataCopyExtParams params{1, static_cast<uint32_t>(count * sizeof(T)), 0, 0, 0};
    DataCopyPadExtParams<T> pad{true, 0, padding, static_cast<T>(0)};
    AscendC::DataCopyPad(x, inputGMX[offset], params, pad);
    AscendC::DataCopyPad(lower, inputGMMin[offset], params, pad);
    AscendC::DataCopyPad(upper, inputGMMax[offset], params, pad);
    inputQueueX.EnQue(x);
    inputQueueMin.EnQue(lower);
    inputQueueMax.EnQue(upper);
}

template <typename T>
__aicore__ inline void ClipByValue<T>::Compute(int64_t count)
{
    auto x = inputQueueX.DeQue<T>();
    auto lower = inputQueueMin.DeQue<T>();
    auto upper = inputQueueMax.DeQue<T>();
    auto y = outputQueueY.AllocTensor<T>();
    AscendC::Min(y, x, upper, static_cast<int32_t>(count));
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Max(y, y, lower, static_cast<int32_t>(count));
    outputQueueY.EnQue(y);
    inputQueueX.FreeTensor(x);
    inputQueueMin.FreeTensor(lower);
    inputQueueMax.FreeTensor(upper);
}

template <typename T>
__aicore__ inline void ClipByValue<T>::CopyOut(int64_t offset, int64_t count)
{
    auto y = outputQueueY.DeQue<T>();
    DataCopyExtParams params{1, static_cast<uint32_t>(count * sizeof(T)), 0, 0, 0};
    AscendC::DataCopyPad(outputGMY[offset], y, params);
    outputQueueY.FreeTensor(y);
}

template <typename T>
__aicore__ inline void ClipByValue<T>::Process()
{
    for (int64_t offset = 0; offset < blockLength_; offset += ubLength_) {
        const int64_t remaining = blockLength_ - offset;
        const int64_t count = remaining < ubLength_ ? remaining : ubLength_;
        CopyIn(offset, count);
        Compute(count);
        CopyOut(offset, count);
    }
}
} // namespace NsClipByValue
#endif // CLIPBYVALUE_H
