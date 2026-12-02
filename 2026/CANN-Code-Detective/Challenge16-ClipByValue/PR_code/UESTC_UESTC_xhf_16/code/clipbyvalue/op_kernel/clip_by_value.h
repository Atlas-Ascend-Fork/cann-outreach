/*!
 * \file clip_by_value.h
 * \brief ClipByValue 算子 kernel 类定义
 *
 * 计算公式：y = max(min(x, clip_value_max), clip_value_min)
 * 三输入结构（同挑战 14 的三队列编排），复用 Max/Min 指令完成两次裁剪，无需临时 Tensor
 */

#ifndef CLIP_BY_VALUE_H
#define CLIP_BY_VALUE_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "clip_by_value_tiling_data.h"
#include "clip_by_value_tiling_key.h"

namespace NsClipByValue {

using namespace AscendC;

template <typename T>
class ClipByValue {
public:
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR clipValueMin, GM_ADDR clipValueMax, GM_ADDR y,
                                const ClipByValueTilingData& tilingData)
    {
        if (tilingData.totalNum <= 0 || tilingData.blockFactor <= 0 || tilingData.ubFactor <= 0) {
            return;
        }
        const int64_t block = GetBlockIdx();
        if (block > (tilingData.totalNum - 1) / tilingData.blockFactor) {
            return;
        }
        const int64_t start = block * tilingData.blockFactor;
        const int64_t remaining = tilingData.totalNum - start;
        blockLength_ = remaining < tilingData.blockFactor ? remaining : tilingData.blockFactor;
        tileLength_ = tilingData.ubFactor;
        inputX_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x) + start, blockLength_);
        inputMin_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(clipValueMin) + start, blockLength_);
        inputMax_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(clipValueMax) + start, blockLength_);
        outputY_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(y) + start, blockLength_);
        const uint32_t tileBytes = static_cast<uint32_t>(tileLength_ * sizeof(T));
        pipe_.InitBuffer(xQueue_, CLIP_BY_VALUE_BUFFER_COUNT, tileBytes);
        pipe_.InitBuffer(minQueue_, CLIP_BY_VALUE_BUFFER_COUNT, tileBytes);
        pipe_.InitBuffer(maxQueue_, CLIP_BY_VALUE_BUFFER_COUNT, tileBytes);
        pipe_.InitBuffer(outQueue_, CLIP_BY_VALUE_BUFFER_COUNT, tileBytes);
    }

    __aicore__ inline void Process()
    {
        if (tileLength_ <= 0) {
            return;
        }
        int64_t offset = 0;
        while (offset < blockLength_) {
            const int64_t remaining = blockLength_ - offset;
            const uint32_t count = static_cast<uint32_t>(remaining < tileLength_ ? remaining : tileLength_);
            CopyInput(xQueue_, inputX_, offset, count);
            CopyInput(minQueue_, inputMin_, offset, count);
            CopyInput(maxQueue_, inputMax_, offset, count);
            Compute(count);
            CopyOut(offset, count);
            offset += count;
        }
    }

private:
    using InputQueue = TQue<QuePosition::VECIN, CLIP_BY_VALUE_BUFFER_COUNT>;
    __aicore__ inline void CopyInput(InputQueue& queue, GlobalTensor<T>& input, int64_t offset, uint32_t count)
    {
        auto local = queue.AllocTensor<T>();
        const uint32_t bytes = count * sizeof(T);
        if (bytes % CLIP_BY_VALUE_ALIGNMENT_BYTES == 0) {
            DataCopy(local, input[offset], count);
        } else {
            const DataCopyExtParams copy{1, bytes, 0, 0, 0};
            const DataCopyPadExtParams<T> pad{false, 0, 0, 0};
            DataCopyPad(local, input[offset], copy, pad);
        }
        queue.EnQue(local);
    }

    __aicore__ inline void Compute(uint32_t count)
    {
        auto x = xQueue_.DeQue<T>();
        auto lower = minQueue_.DeQue<T>();
        auto upper = maxQueue_.DeQue<T>();
        auto result = outQueue_.AllocTensor<T>();
        Min(result, x, upper, count);
        Max(result, result, lower, count);
        xQueue_.FreeTensor(x);
        minQueue_.FreeTensor(lower);
        maxQueue_.FreeTensor(upper);
        outQueue_.EnQue(result);
    }

    __aicore__ inline void CopyOut(int64_t offset, uint32_t count)
    {
        auto result = outQueue_.DeQue<T>();
        const uint32_t bytes = count * sizeof(T);
        if (bytes % CLIP_BY_VALUE_ALIGNMENT_BYTES == 0) {
            DataCopy(outputY_[offset], result, count);
        } else {
            const DataCopyExtParams copy{1, bytes, 0, 0, 0};
            DataCopyPad(outputY_[offset], result, copy);
        }
        outQueue_.FreeTensor(result);
    }

    TPipe pipe_;
    InputQueue xQueue_, minQueue_, maxQueue_;
    TQue<QuePosition::VECOUT, CLIP_BY_VALUE_BUFFER_COUNT> outQueue_;
    GlobalTensor<T> inputX_, inputMin_, inputMax_, outputY_;
    int64_t blockLength_ = 0;
    int64_t tileLength_ = 0;
};

} // namespace NsClipByValue
#endif // CLIP_BY_VALUE_H
