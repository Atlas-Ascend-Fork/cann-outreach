/*!
 * \file less_equal.h
 * \brief Elementwise LessEqual with one-byte boolean output.
 */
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
    __aicore__ inline void Init(GM_ADDR x1, GM_ADDR x2, GM_ADDR y,
                               const LessEqualTilingData* tilingData)
    {
        const int64_t offset = static_cast<int64_t>(GetBlockIdx()) * tilingData->blockFactor;
        const int64_t remaining = tilingData->totalNum - offset;
        blockLength_ = remaining > 0
            ? (remaining < tilingData->blockFactor ? remaining : tilingData->blockFactor) : 0;
        // Bound UB allocation even when a CPU-UT fixture requests the whole input.
        ubLength_ = tilingData->ubFactor > 0 && tilingData->ubFactor < 1024
            ? tilingData->ubFactor : 1024;
        inputGMX1.SetGlobalBuffer((__gm__ T*)x1 + offset, blockLength_);
        inputGMX2.SetGlobalBuffer((__gm__ T*)x2 + offset, blockLength_);
        outputGMY.SetGlobalBuffer((__gm__ uint8_t*)y + offset, blockLength_);
        const int64_t capacity = ((ubLength_ + 255) / 256) * 256;
        pipe.InitBuffer(inputQueueX1, BUFFER_NUM, capacity * sizeof(T));
        pipe.InitBuffer(inputQueueX2, BUFFER_NUM, capacity * sizeof(T));
        pipe.InitBuffer(outputQueueY, BUFFER_NUM, capacity * sizeof(uint8_t));
        pipe.InitBuffer(maskBuffer, capacity / 8);
        pipe.InitBuffer(trueBuffer, capacity * sizeof(half));
        pipe.InitBuffer(falseBuffer, capacity * sizeof(half));
    }

    __aicore__ inline void Process()
    {
        for (int64_t progress = 0; progress < blockLength_; progress += ubLength_) {
            const int64_t remaining = blockLength_ - progress;
            const int64_t count = remaining < ubLength_ ? remaining : ubLength_;
            CopyIn(progress, count);
            Compute(count);
            CopyOut(progress, count);
        }
    }

private:
    __aicore__ inline void CopyIn(int64_t progress, int64_t count)
    {
        auto x1 = inputQueueX1.AllocTensor<T>();
        auto x2 = inputQueueX2.AllocTensor<T>();
        if ((count * sizeof(T)) % 32 == 0) {
            DataCopy(x1, inputGMX1[progress], count);
            DataCopy(x2, inputGMX2[progress], count);
        } else {
            DataCopyExtParams copy{1, static_cast<uint32_t>(count * sizeof(T)), 0, 0, 0};
            DataCopyPadExtParams<T> padding{false, 0, 0, 0};
            DataCopyPad(x1, inputGMX1[progress], copy, padding);
            DataCopyPad(x2, inputGMX2[progress], copy, padding);
        }
        inputQueueX1.EnQue(x1);
        inputQueueX2.EnQue(x2);
    }

    __aicore__ inline void Compute(int64_t count)
    {
        auto x1 = inputQueueX1.DeQue<T>();
        auto x2 = inputQueueX2.DeQue<T>();
        auto y = outputQueueY.AllocTensor<uint8_t>();
        auto mask = maskBuffer.Get<uint8_t>();
        auto trueValues = trueBuffer.Get<half>();
        auto falseValues = falseBuffer.Get<half>();
        // Compare the original dtype: converting float32 inputs to half can change <=.
        Compare(mask, x1, x2, CMPMODE::LE, count);
        Duplicate(trueValues, static_cast<half>(1), count);
        Duplicate(falseValues, static_cast<half>(0), count);
        PipeBarrier<PIPE_V>();
        Select(trueValues, mask, trueValues, falseValues,
               SELMODE::VSEL_TENSOR_TENSOR_MODE, count);
        PipeBarrier<PIPE_V>();
        Cast(y, trueValues, RoundMode::CAST_NONE, count);
        outputQueueY.EnQue(y);
        inputQueueX1.FreeTensor(x1);
        inputQueueX2.FreeTensor(x2);
    }

    __aicore__ inline void CopyOut(int64_t progress, int64_t count)
    {
        auto y = outputQueueY.DeQue<uint8_t>();
        if (count % 32 == 0) {
            DataCopy(outputGMY[progress], y, count);
        } else {
            DataCopyExtParams copy{1, static_cast<uint32_t>(count), 0, 0, 0};
            DataCopyPad(outputGMY[progress], y, copy);
        }
        outputQueueY.FreeTensor(y);
    }

    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueueX1;
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueueX2;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outputQueueY;
    TBuf<QuePosition::VECCALC> maskBuffer;
    TBuf<QuePosition::VECCALC> trueBuffer;
    TBuf<QuePosition::VECCALC> falseBuffer;
    GlobalTensor<T> inputGMX1;
    GlobalTensor<T> inputGMX2;
    GlobalTensor<uint8_t> outputGMY;
    int64_t blockLength_ = 0;
    int64_t ubLength_ = 0;
};
} // namespace NsLessEqual
#endif // LESSEQUAL_H
