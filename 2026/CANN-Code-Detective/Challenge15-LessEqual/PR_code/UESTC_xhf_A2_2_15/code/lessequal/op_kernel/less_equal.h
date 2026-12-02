#ifndef LESS_EQUAL_H
#define LESS_EQUAL_H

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
        const int64_t start = static_cast<int64_t>(GetBlockIdx()) * data->blockFactor;
        if (start >= data->totalNum || data->ubFactor <= 0) {
            return;
        }
        const int64_t remaining = data->totalNum - start;
        blockLength = remaining < data->blockFactor ? remaining : data->blockFactor;
        tileLength = static_cast<uint32_t>(data->ubFactor);
        inputX1.SetGlobalBuffer((__gm__ T*)x1 + start, blockLength);
        inputX2.SetGlobalBuffer((__gm__ T*)x2 + start, blockLength);
        outputY.SetGlobalBuffer((__gm__ uint8_t*)y + start, blockLength);

        pipe.InitBuffer(queueX1, BUFFER_NUM, tileLength * sizeof(T));
        pipe.InitBuffer(queueX2, BUFFER_NUM, tileLength * sizeof(T));
        pipe.InitBuffer(queueY, BUFFER_NUM, tileLength);
        pipe.InitBuffer(maskBuffer, (tileLength + 255) / 256 * 32);
        pipe.InitBuffer(trueBuffer, tileLength * sizeof(T));
        pipe.InitBuffer(falseBuffer, tileLength * sizeof(T));
        pipe.InitBuffer(selectedBuffer, tileLength * sizeof(T));
        if constexpr (sizeof(T) == sizeof(float)) {
            pipe.InitBuffer(halfBuffer, tileLength * sizeof(half));
        }
    }

    __aicore__ inline void Process()
    {
        for (int64_t offset = 0; offset < blockLength; offset += tileLength) {
            const int64_t remaining = blockLength - offset;
            const uint32_t count = remaining < tileLength ? static_cast<uint32_t>(remaining) : tileLength;
            auto x1 = queueX1.AllocTensor<T>();
            auto x2 = queueX2.AllocTensor<T>();
            CopyIn(x1, inputX1, offset, count);
            CopyIn(x2, inputX2, offset, count);
            queueX1.EnQue(x1);
            queueX2.EnQue(x2);
            Compute(count);
            CopyOut(offset, count);
        }
    }

private:
    __aicore__ inline void CopyIn(LocalTensor<T>& local, GlobalTensor<T>& global, int64_t offset, uint32_t count)
    {
        constexpr uint32_t elementsPerBlock = 32 / sizeof(T);
        const uint32_t tail = count % elementsPerBlock;
        if (tail == 0) {
            DataCopy(local, global[offset], count);
        } else {
            DataCopyExtParams params{1, static_cast<uint32_t>(count * sizeof(T)), 0, 0, 0};
            DataCopyPadExtParams<T> padding{true, 0, static_cast<uint8_t>(elementsPerBlock - tail), static_cast<T>(0)};
            DataCopyPad(local, global[offset], params, padding);
        }
    }

    __aicore__ inline void Compute(uint32_t count)
    {
        constexpr uint32_t elementsPerBlock = 32 / sizeof(T);
        const uint32_t copied = (count + elementsPerBlock - 1) / elementsPerBlock * elementsPerBlock;
        auto x1 = queueX1.DeQue<T>();
        auto x2 = queueX2.DeQue<T>();
        auto y = queueY.AllocTensor<uint8_t>();
        auto mask = maskBuffer.Get<uint8_t>();
        auto ones = trueBuffer.Get<T>();
        auto zeros = falseBuffer.Get<T>();
        auto selected = selectedBuffer.Get<T>();

        // Initialize the extra vector lanes past the last DMA block.
        if (copied < tileLength) {
            Duplicate(x1[copied], static_cast<T>(0), tileLength - copied);
            Duplicate(x2[copied], static_cast<T>(0), tileLength - copied);
            PipeBarrier<PIPE_V>();
        }
        Compare(mask, x1, x2, CMPMODE::LE, tileLength);
        Duplicate(ones, static_cast<T>(1), tileLength);
        Duplicate(zeros, static_cast<T>(0), tileLength);
        PipeBarrier<PIPE_V>();
        Select(selected, mask, ones, zeros, SELMODE::VSEL_TENSOR_TENSOR_MODE, tileLength);
        PipeBarrier<PIPE_V>();
        if constexpr (sizeof(T) == sizeof(float)) {
            auto converted = halfBuffer.Get<half>();
            Cast(converted, selected, RoundMode::CAST_NONE, tileLength);
            PipeBarrier<PIPE_V>();
            Cast(y, converted, RoundMode::CAST_RINT, tileLength);
        } else {
            Cast(y, selected, RoundMode::CAST_RINT, tileLength);
        }
        queueY.EnQue(y);
        queueX1.FreeTensor(x1);
        queueX2.FreeTensor(x2);
    }

    __aicore__ inline void CopyOut(int64_t offset, uint32_t count)
    {
        auto y = queueY.DeQue<uint8_t>();
        if (count % 32 == 0) {
            DataCopy(outputY[offset], y, count);
        } else {
            DataCopyExtParams params{1, count, 0, 0, 0};
            DataCopyPad(outputY[offset], y, params);
        }
        queueY.FreeTensor(y);
    }

    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> queueX1;
    TQue<QuePosition::VECIN, BUFFER_NUM> queueX2;
    TQue<QuePosition::VECOUT, BUFFER_NUM> queueY;
    TBuf<QuePosition::VECCALC> maskBuffer, trueBuffer, falseBuffer, selectedBuffer, halfBuffer;
    GlobalTensor<T> inputX1, inputX2;
    GlobalTensor<uint8_t> outputY;
    int64_t blockLength = 0;
    uint32_t tileLength = 0;
};
} // namespace NsLessEqual
#endif
