#ifndef CLIP_BY_VALUE_H
#define CLIP_BY_VALUE_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "clip_by_value_tiling_data.h"
#include "clip_by_value_tiling_key.h"

namespace NsClipByValue {
using namespace AscendC;
constexpr uint32_t BUFFER_NUM = 2;
constexpr uint32_t DMA_ALIGNMENT = 32;

template <typename T>
class ClipByValue {
public:
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR minValue, GM_ADDR maxValue, GM_ADDR y,
                                 const ClipByValueTilingData* data)
    {
        const int64_t start = static_cast<int64_t>(GetBlockIdx()) * data->blockFactor;
        if (start >= data->totalNum || data->ubFactor <= 0) {
            return;
        }
        const int64_t remaining = data->totalNum - start;
        blockLength = remaining < data->blockFactor ? remaining : data->blockFactor;
        tileLength = static_cast<uint32_t>(data->ubFactor);
        xGlobal.SetGlobalBuffer((__gm__ T*)x + start, blockLength);
        minGlobal.SetGlobalBuffer((__gm__ T*)minValue + start, blockLength);
        maxGlobal.SetGlobalBuffer((__gm__ T*)maxValue + start, blockLength);
        yGlobal.SetGlobalBuffer((__gm__ T*)y + start, blockLength);

        const uint32_t bytes = tileLength * sizeof(T);
        pipe.InitBuffer(xQueue, BUFFER_NUM, bytes);
        pipe.InitBuffer(minQueue, BUFFER_NUM, bytes);
        pipe.InitBuffer(maxQueue, BUFFER_NUM, bytes);
        pipe.InitBuffer(yQueue, BUFFER_NUM, bytes);
    }

    __aicore__ inline void Process()
    {
        for (int64_t offset = 0; offset < blockLength; offset += tileLength) {
            const int64_t remaining = blockLength - offset;
            const uint32_t count = remaining < tileLength ? static_cast<uint32_t>(remaining) : tileLength;
            CopyIn(offset, count);
            Compute(count);
            CopyOut(offset, count);
        }
    }

private:
    __aicore__ inline void Load(LocalTensor<T>& local, GlobalTensor<T>& source, int64_t offset, uint32_t count)
    {
        const uint32_t bytes = count * sizeof(T);
        if (bytes % DMA_ALIGNMENT == 0) {
            DataCopy(local, source[offset], count);
        } else {
            DataCopyExtParams copy{1, bytes, 0, 0, 0};
            DataCopyPadExtParams<T> pad{false, 0, 0, 0};
            DataCopyPad(local, source[offset], copy, pad);
        }
    }

    __aicore__ inline void CopyIn(int64_t offset, uint32_t count)
    {
        auto x = xQueue.AllocTensor<T>();
        auto minValue = minQueue.AllocTensor<T>();
        auto maxValue = maxQueue.AllocTensor<T>();
        Load(x, xGlobal, offset, count);
        Load(minValue, minGlobal, offset, count);
        Load(maxValue, maxGlobal, offset, count);
        xQueue.EnQue(x);
        minQueue.EnQue(minValue);
        maxQueue.EnQue(maxValue);
    }

    __aicore__ inline void Compute(uint32_t count)
    {
        auto x = xQueue.DeQue<T>();
        auto minValue = minQueue.DeQue<T>();
        auto maxValue = maxQueue.DeQue<T>();
        auto y = yQueue.AllocTensor<T>();
        Min(y, x, maxValue, count);
        PipeBarrier<PIPE_V>();
        Max(y, y, minValue, count);
        yQueue.EnQue(y);
        xQueue.FreeTensor(x);
        minQueue.FreeTensor(minValue);
        maxQueue.FreeTensor(maxValue);
    }

    __aicore__ inline void CopyOut(int64_t offset, uint32_t count)
    {
        auto y = yQueue.DeQue<T>();
        const uint32_t bytes = count * sizeof(T);
        if (bytes % DMA_ALIGNMENT == 0) {
            DataCopy(yGlobal[offset], y, count);
        } else {
            DataCopyExtParams copy{1, bytes, 0, 0, 0};
            DataCopyPad(yGlobal[offset], y, copy);
        }
        yQueue.FreeTensor(y);
    }

    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> xQueue, minQueue, maxQueue;
    TQue<QuePosition::VECOUT, BUFFER_NUM> yQueue;
    GlobalTensor<T> xGlobal, minGlobal, maxGlobal, yGlobal;
    int64_t blockLength = 0;
    uint32_t tileLength = 0;
};
} // namespace NsClipByValue

#endif
