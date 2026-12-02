/*!
 * \file less_equal.h
 * \brief LessEqual 算子 kernel 类定义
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
constexpr int64_t CMP_ALIGN_ELEMS = 128;

template <typename T>
class LessEqual {
public:
    __aicore__ inline LessEqual() {}

    __aicore__ inline void Init(GM_ADDR x1, GM_ADDR x2, GM_ADDR y, const LessEqualTilingData* tilingData)
    {
        const int64_t coreId = static_cast<int64_t>(GetBlockIdx());
        const int64_t offset = coreId * tilingData->blockFactor;
        blockLength_ = tilingData->totalNum - offset;
        if (blockLength_ > tilingData->blockFactor) {
            blockLength_ = tilingData->blockFactor;
        }
        if (blockLength_ <= 0) {
            blockLength_ = 0;
            return;
        }
        ubLength_ = tilingData->ubFactor;
        if (ubLength_ <= 0) {
            blockLength_ = 0;
            return;
        }

        inputGMX1.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x1) + offset, blockLength_);
        inputGMX2.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x2) + offset, blockLength_);
        outputGMY.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(y) + offset, blockLength_);

        pipe.InitBuffer(inputQueueX1, BUFFER_NUM, static_cast<int32_t>(ubLength_ * sizeof(T)));
        pipe.InitBuffer(inputQueueX2, BUFFER_NUM, static_cast<int32_t>(ubLength_ * sizeof(T)));
        pipe.InitBuffer(outputQueueY, BUFFER_NUM, static_cast<int32_t>(ubLength_ * sizeof(uint8_t)));

        int64_t maskBytes = (ubLength_ + 7) / 8;
        maskBytes = ((maskBytes + 31) / 32) * 32;
        pipe.InitBuffer(maskBuf_, static_cast<int32_t>(maskBytes));
        pipe.InitBuffer(onesBuf_, static_cast<int32_t>(ubLength_ * sizeof(half)));
        pipe.InitBuffer(selBuf_, static_cast<int32_t>(ubLength_ * sizeof(half)));
    }

    __aicore__ inline void Process()
    {
        if (blockLength_ <= 0) {
            return;
        }
        const int64_t totalBlock = (blockLength_ + ubLength_ - 1) / ubLength_;
        for (int64_t progress = 0; progress < totalBlock; ++progress) {
            const int64_t remain = blockLength_ - progress * ubLength_;
            const int64_t currentNum = remain < ubLength_ ? remain : ubLength_;
            CopyIn(progress, currentNum);
            Compute(currentNum);
            CopyOut(progress, currentNum);
        }
    }

private:
    __aicore__ inline void CopyIn(int64_t progress, int64_t currentNum)
    {
        LocalTensor<T> x1Local = inputQueueX1.AllocTensor<T>();
        LocalTensor<T> x2Local = inputQueueX2.AllocTensor<T>();

        DataCopyExtParams copyParams{};
        copyParams.blockCount = 1;
        copyParams.blockLen = static_cast<uint32_t>(currentNum * sizeof(T));
        copyParams.srcStride = 0;
        copyParams.dstStride = 0;

        DataCopyPadExtParams<T> padParams{};
        padParams.isPad = false;
        padParams.leftPadding = 0;
        padParams.rightPadding = 0;

        DataCopyPad(x1Local, inputGMX1[progress * ubLength_], copyParams, padParams);
        DataCopyPad(x2Local, inputGMX2[progress * ubLength_], copyParams, padParams);
        inputQueueX1.EnQue(x1Local);
        inputQueueX2.EnQue(x2Local);
    }

    __aicore__ inline void Compute(int64_t currentNum)
    {
        LocalTensor<T> x1Local = inputQueueX1.DeQue<T>();
        LocalTensor<T> x2Local = inputQueueX2.DeQue<T>();
        LocalTensor<uint8_t> yLocal = outputQueueY.AllocTensor<uint8_t>();
        LocalTensor<uint8_t> maskLocal = maskBuf_.Get<uint8_t>();
        LocalTensor<half> onesLocal = onesBuf_.Get<half>();
        LocalTensor<half> selLocal = selBuf_.Get<half>();

        // 尾部补齐到 128 元素：Compare 要求 count*sizeof(T) 为 256B 整数倍，
        // Select(T=half) 每个 repeat 正好消费 128 bit。
        const int64_t cmpCount64 = ((currentNum + CMP_ALIGN_ELEMS - 1) / CMP_ALIGN_ELEMS) * CMP_ALIGN_ELEMS;
        const uint32_t cmpCount = static_cast<uint32_t>(cmpCount64);

        // y = (x1 <= x2) ? 1 : 0
        Duplicate(onesLocal, static_cast<half>(1.0f), cmpCount);
        Compare(maskLocal, x1Local, x2Local, CMPMODE::LE, cmpCount);
        Select(selLocal, maskLocal, onesLocal, static_cast<half>(0.0f),
               SELMODE::VSEL_TENSOR_SCALAR_MODE, cmpCount);
        Cast(yLocal, selLocal, RoundMode::CAST_NONE, cmpCount);

        inputQueueX1.FreeTensor(x1Local);
        inputQueueX2.FreeTensor(x2Local);
        outputQueueY.EnQue<uint8_t>(yLocal);
    }

    __aicore__ inline void CopyOut(int64_t progress, int64_t currentNum)
    {
        LocalTensor<uint8_t> yLocal = outputQueueY.DeQue<uint8_t>();

        DataCopyExtParams copyParams{};
        copyParams.blockCount = 1;
        copyParams.blockLen = static_cast<uint32_t>(currentNum);
        copyParams.srcStride = 0;
        copyParams.dstStride = 0;
        DataCopyPad(outputGMY[progress * ubLength_], yLocal, copyParams);
        outputQueueY.FreeTensor(yLocal);
    }

private:
    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueueX1;
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueueX2;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outputQueueY;
    TBuf<TPosition::VECCALC> maskBuf_;
    TBuf<TPosition::VECCALC> onesBuf_;
    TBuf<TPosition::VECCALC> selBuf_;

    GlobalTensor<T> inputGMX1;
    GlobalTensor<T> inputGMX2;
    GlobalTensor<uint8_t> outputGMY;

    int64_t blockLength_ = 0;
    int64_t ubLength_ = 0;
};

} // namespace NsLessEqual
#endif // LESSEQUAL_H
