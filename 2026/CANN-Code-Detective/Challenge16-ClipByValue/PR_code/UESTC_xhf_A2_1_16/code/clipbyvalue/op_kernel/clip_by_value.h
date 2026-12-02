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
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR clipValueMin, GM_ADDR clipValueMax, GM_ADDR y,
                               const ClipByValueTilingData* data)
    {
        blockLength = data->blockFactor;
        tileLength = data->ubFactor;
        const int64_t offset = static_cast<int64_t>(GetBlockIdx()) * blockLength;
        xGlobal.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x) + offset, blockLength);
        minGlobal.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(clipValueMin) + offset, blockLength);
        maxGlobal.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(clipValueMax) + offset, blockLength);
        yGlobal.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(y) + offset, blockLength);

        const uint32_t tileBytes = static_cast<uint32_t>(tileLength * sizeof(T));
        pipe.InitBuffer(xQueue, BUFFER_NUM, tileBytes);
        pipe.InitBuffer(minQueue, BUFFER_NUM, tileBytes);
        pipe.InitBuffer(maxQueue, BUFFER_NUM, tileBytes);
        pipe.InitBuffer(yQueue, BUFFER_NUM, tileBytes);
    }

    __aicore__ inline void Process()
    {
        for (int64_t offset = 0; offset < blockLength; offset += tileLength) {
            const int64_t remaining = blockLength - offset;
            const uint32_t count = static_cast<uint32_t>(remaining < tileLength ? remaining : tileLength);
            CopyIn(offset, count);
            Compute(count);
            CopyOut(offset, count);
        }
    }

private:
    __aicore__ inline void CopyIn(int64_t offset, uint32_t count)
    {
        auto x = xQueue.AllocTensor<T>();
        auto minBound = minQueue.AllocTensor<T>();
        auto maxBound = maxQueue.AllocTensor<T>();
        DataCopy(x, xGlobal[offset], count);
        DataCopy(minBound, minGlobal[offset], count);
        DataCopy(maxBound, maxGlobal[offset], count);
        xQueue.EnQue(x);
        minQueue.EnQue(minBound);
        maxQueue.EnQue(maxBound);
    }

    __aicore__ inline void Compute(uint32_t count)
    {
        auto x = xQueue.DeQue<T>();
        auto minBound = minQueue.DeQue<T>();
        auto maxBound = maxQueue.DeQue<T>();
        auto y = yQueue.AllocTensor<T>();

        // Apply the upper bound first. Reversed bounds therefore produce the lower bound.
        Min(y, x, maxBound, count);
        PipeBarrier<PIPE_V>();
        Max(y, y, minBound, count);

        yQueue.EnQue(y);
        xQueue.FreeTensor(x);
        minQueue.FreeTensor(minBound);
        maxQueue.FreeTensor(maxBound);
    }

    __aicore__ inline void CopyOut(int64_t offset, uint32_t count)
    {
        auto y = yQueue.DeQue<T>();
        DataCopy(yGlobal[offset], y, count);
        yQueue.FreeTensor(y);
    }

    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> xQueue, minQueue, maxQueue;
    TQue<QuePosition::VECOUT, BUFFER_NUM> yQueue;
    GlobalTensor<T> xGlobal, minGlobal, maxGlobal, yGlobal;
    int64_t blockLength = 0;
    int64_t tileLength = 0;
};
} // namespace NsClipByValue
#endif
