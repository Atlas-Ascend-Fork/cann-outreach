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

constexpr int32_t BUFFER_NUM = 1;

template <typename DT_X>
class ClipByValue {
public:
    __aicore__ inline ClipByValue() {}

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR clipValueMin, GM_ADDR clipValueMax, GM_ADDR y,
                                const ClipByValueTilingData* tilingData)
    {
        const int64_t blockOffset = GetBlockIdx() * tilingData->blockFactor;
        const int64_t remaining = tilingData->totalNum - blockOffset;
        if (remaining <= 0) {
            return;
        }
        blockLength = remaining < tilingData->blockFactor ? remaining : tilingData->blockFactor;
        tileLength = tilingData->ubFactor;

        xGm.SetGlobalBuffer(reinterpret_cast<__gm__ DT_X*>(x) + blockOffset, blockLength);
        minGm.SetGlobalBuffer(reinterpret_cast<__gm__ DT_X*>(clipValueMin) + blockOffset, blockLength);
        maxGm.SetGlobalBuffer(reinterpret_cast<__gm__ DT_X*>(clipValueMax) + blockOffset, blockLength);
        yGm.SetGlobalBuffer(reinterpret_cast<__gm__ DT_X*>(y) + blockOffset, blockLength);

        const uint32_t tileBytes = tileLength * sizeof(DT_X);
        pipe.InitBuffer(xQueue, BUFFER_NUM, tileBytes);
        pipe.InitBuffer(minQueue, BUFFER_NUM, tileBytes);
        pipe.InitBuffer(maxQueue, BUFFER_NUM, tileBytes);
        pipe.InitBuffer(yQueue, BUFFER_NUM, tileBytes);
    }

    __aicore__ inline void Process()
    {
        for (int64_t offset = 0; offset < blockLength; offset += tileLength) {
            const int64_t remaining = blockLength - offset;
            const uint32_t count = remaining < tileLength ? remaining : tileLength;
            CopyIn(offset, count);
            Compute(count);
            CopyOut(offset, count);
        }
    }

private:
    __aicore__ inline void CopyIn(int64_t offset, uint32_t count)
    {
        auto xLocal = xQueue.AllocTensor<DT_X>();
        auto minLocal = minQueue.AllocTensor<DT_X>();
        auto maxLocal = maxQueue.AllocTensor<DT_X>();
        DataCopy(xLocal, xGm[offset], count);
        DataCopy(minLocal, minGm[offset], count);
        DataCopy(maxLocal, maxGm[offset], count);
        xQueue.EnQue(xLocal);
        minQueue.EnQue(minLocal);
        maxQueue.EnQue(maxLocal);
    }

    __aicore__ inline void Compute(uint32_t count)
    {
        auto xLocal = xQueue.DeQue<DT_X>();
        auto minLocal = minQueue.DeQue<DT_X>();
        auto maxLocal = maxQueue.DeQue<DT_X>();
        auto yLocal = yQueue.AllocTensor<DT_X>();

        Min(yLocal, xLocal, maxLocal, count);
        PipeBarrier<PIPE_V>();
        Max(yLocal, yLocal, minLocal, count);
        yQueue.EnQue(yLocal);

        xQueue.FreeTensor(xLocal);
        minQueue.FreeTensor(minLocal);
        maxQueue.FreeTensor(maxLocal);
    }

    __aicore__ inline void CopyOut(int64_t offset, uint32_t count)
    {
        auto yLocal = yQueue.DeQue<DT_X>();
        DataCopy(yGm[offset], yLocal, count);
        yQueue.FreeTensor(yLocal);
    }

private:
    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> xQueue;
    TQue<QuePosition::VECIN, BUFFER_NUM> minQueue;
    TQue<QuePosition::VECIN, BUFFER_NUM> maxQueue;
    TQue<QuePosition::VECOUT, BUFFER_NUM> yQueue;
    GlobalTensor<DT_X> xGm;
    GlobalTensor<DT_X> minGm;
    GlobalTensor<DT_X> maxGm;
    GlobalTensor<DT_X> yGm;
    int64_t blockLength = 0;
    int64_t tileLength = 0;
};

} // namespace NsClipByValue
#endif // CLIP_BY_VALUE_H
