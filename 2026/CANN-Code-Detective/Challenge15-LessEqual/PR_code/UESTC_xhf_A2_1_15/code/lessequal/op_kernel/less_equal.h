#ifndef LESSEQUAL_H
#define LESSEQUAL_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "less_equal_tiling_data.h"
#include "less_equal_tiling_key.h"

namespace NsLessEqual {
using namespace AscendC;
constexpr int32_t BUFFER_NUM = 2;

template <typename T>
class LessEqual {
public:
    __aicore__ inline void Init(GM_ADDR x1, GM_ADDR x2, GM_ADDR y, const LessEqualTilingData* data)
    {
        blockLength = data->blockFactor;
        tileLength = data->ubFactor;
        const int64_t offset = static_cast<int64_t>(GetBlockIdx()) * blockLength;
        x1Global.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x1) + offset, blockLength);
        x2Global.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x2) + offset, blockLength);
        yGlobal.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(y) + offset, blockLength);
        pipe.InitBuffer(x1Queue, BUFFER_NUM, tileLength * sizeof(T));
        pipe.InitBuffer(x2Queue, BUFFER_NUM, tileLength * sizeof(T));
        pipe.InitBuffer(yQueue, BUFFER_NUM, tileLength);
        pipe.InitBuffer(maskBuffer, tileLength / 8);
        pipe.InitBuffer(onesBuffer, tileLength * sizeof(half));
        pipe.InitBuffer(zerosBuffer, tileLength * sizeof(half));
        pipe.InitBuffer(selectedBuffer, tileLength * sizeof(half));
        Duplicate(onesBuffer.Get<half>(), static_cast<half>(1), tileLength);
        Duplicate(zerosBuffer.Get<half>(), static_cast<half>(0), tileLength);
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
        auto x1 = x1Queue.AllocTensor<T>();
        auto x2 = x2Queue.AllocTensor<T>();
        DataCopy(x1, x1Global[offset], count);
        DataCopy(x2, x2Global[offset], count);
        x1Queue.EnQue(x1);
        x2Queue.EnQue(x2);
    }

    __aicore__ inline void Compute(uint32_t count)
    {
        auto x1 = x1Queue.DeQue<T>();
        auto x2 = x2Queue.DeQue<T>();
        auto y = yQueue.AllocTensor<uint8_t>();
        auto mask = maskBuffer.Get<uint8_t>();
        auto selected = selectedBuffer.Get<half>();
        // Compare at input precision, then expand the packed bits into exact 1/0 values.
        Compare(mask, x1, x2, CMPMODE::LE, count);
        PipeBarrier<PIPE_V>();
        Select(selected, mask, onesBuffer.Get<half>(), zerosBuffer.Get<half>(),
               SELMODE::VSEL_TENSOR_TENSOR_MODE, count);
        PipeBarrier<PIPE_V>();
        Cast(y, selected, RoundMode::CAST_NONE, count);
        yQueue.EnQue(y);
        x1Queue.FreeTensor(x1);
        x2Queue.FreeTensor(x2);
    }

    __aicore__ inline void CopyOut(int64_t offset, uint32_t count)
    {
        auto y = yQueue.DeQue<uint8_t>();
        DataCopy(yGlobal[offset], y, count);
        yQueue.FreeTensor(y);
    }

    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> x1Queue, x2Queue;
    TQue<QuePosition::VECOUT, BUFFER_NUM> yQueue;
    TBuf<QuePosition::VECCALC> maskBuffer, onesBuffer, zerosBuffer, selectedBuffer;
    GlobalTensor<T> x1Global, x2Global;
    GlobalTensor<uint8_t> yGlobal;
    int64_t blockLength = 0;
    int64_t tileLength = 0;
};
} // namespace NsLessEqual
#endif
