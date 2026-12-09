/*!
 * \file tanh.h
 * \brief Tanh 算子 kernel 类定义
 */

#ifndef TANH_H
#define TANH_H

#include <type_traits>
#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "tanh_tiling_data.h"
#include "tanh_tiling_key.h"

namespace NsTanh {

using namespace AscendC;

constexpr int32_t BUFFER_NUM = 2;
constexpr int64_t ALIGN_BYTES = 32;
constexpr float TANH_CLAMP_LIMIT = 10.0f;

template <typename T>
class Tanh {
public:
    __aicore__ inline Tanh() {}

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, const TanhTilingData* tilingData);
    __aicore__ inline void Process();

private:
    __aicore__ inline void CopyIn(int64_t progress, int64_t currentNum, int64_t alignedNum);
    __aicore__ inline void CopyOut(int64_t progress, int64_t currentNum, int64_t alignedNum);
    __aicore__ inline void Compute(int64_t alignedNum);

private:
    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueueX;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outputQueueY;
    TBuf<QuePosition::VECCALC> tmpBuf;
    TBuf<QuePosition::VECCALC> fp32Buf;

    GlobalTensor<T> inputGMX;
    GlobalTensor<T> outputGMY;

    int64_t blockLength_ = 0;
    int64_t ubLength_ = 0;
    int64_t alignElem_ = 8;
};

template <typename T>
__aicore__ inline void Tanh<T>::Init(GM_ADDR x, GM_ADDR y, const TanhTilingData* tilingData)
{
    int64_t blockIdx = GetBlockIdx();
    int64_t startOffset = blockIdx * tilingData->blockFactor;
    if (startOffset >= tilingData->totalNum || tilingData->totalNum <= 0) {
        blockLength_ = 0;
        return;
    }

    int64_t remain = tilingData->totalNum - startOffset;
    blockLength_ = (remain < tilingData->blockFactor) ? remain : tilingData->blockFactor;
    ubLength_ = tilingData->ubFactor;
    alignElem_ = ALIGN_BYTES / sizeof(T);

    inputGMX.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x) + startOffset, blockLength_);
    outputGMY.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(y) + startOffset, blockLength_);

    uint32_t ioBytes = static_cast<uint32_t>(ubLength_ * sizeof(T));
    uint32_t fp32Bytes = static_cast<uint32_t>(ubLength_ * sizeof(float));
    pipe.InitBuffer(inputQueueX, BUFFER_NUM, ioBytes);
    pipe.InitBuffer(outputQueueY, BUFFER_NUM, ioBytes);
    pipe.InitBuffer(tmpBuf, fp32Bytes);
    if constexpr (std::is_same_v<T, half>) {
        pipe.InitBuffer(fp32Buf, fp32Bytes);
    }
}

template <typename T>
__aicore__ inline void Tanh<T>::CopyIn(int64_t progress, int64_t currentNum, int64_t alignedNum)
{
    LocalTensor<T> xLocal = inputQueueX.AllocTensor<T>();
    int64_t offset = progress * ubLength_;
    if (currentNum == alignedNum) {
        DataCopy(xLocal, inputGMX[offset], static_cast<uint32_t>(currentNum));
    } else {
        DataCopyExtParams copyParams{1, static_cast<uint32_t>(currentNum * sizeof(T)), 0, 0, 0};
        DataCopyPadExtParams<T> padParams{false, 0, 0, 0};
        DataCopyPad(xLocal, inputGMX[offset], copyParams, padParams);
    }
    inputQueueX.EnQue(xLocal);
}

template <typename T>
__aicore__ inline void Tanh<T>::Compute(int64_t alignedNum)
{
    LocalTensor<T> xLocal = inputQueueX.DeQue<T>();
    LocalTensor<T> yLocal = outputQueueY.AllocTensor<T>();
    LocalTensor<float> tmp = tmpBuf.Get<float>();
    int32_t count = static_cast<int32_t>(alignedNum);

    if constexpr (std::is_same_v<T, half>) {
        LocalTensor<float> xFp32 = fp32Buf.Get<float>();
        Cast(xFp32, xLocal, RoundMode::CAST_NONE, count);
        // Clamp to [-10, 10] to prevent exp(2x) overflow while preserving full FP32/FP16 saturation accuracy
        Mins(xFp32, xFp32, TANH_CLAMP_LIMIT, count);
        Maxs(xFp32, xFp32, -TANH_CLAMP_LIMIT, count);
        // tanh(x) = (exp(2x) - 1) / (exp(2x) + 1)
        Muls(xFp32, xFp32, 2.0f, count);
        Exp(xFp32, xFp32, count);
        Adds(tmp, xFp32, 1.0f, count);
        Adds(xFp32, xFp32, -1.0f, count);
        Div(xFp32, xFp32, tmp, count);
        Cast(yLocal, xFp32, RoundMode::CAST_RINT, count);
    } else {
        // FP32 path: clamp -> exp(2x) -> (e - 1) / (e + 1)
        Mins(yLocal, xLocal, TANH_CLAMP_LIMIT, count);
        Maxs(yLocal, yLocal, -TANH_CLAMP_LIMIT, count);
        Muls(yLocal, yLocal, 2.0f, count);
        Exp(yLocal, yLocal, count);
        Adds(tmp, yLocal, 1.0f, count);
        Adds(yLocal, yLocal, -1.0f, count);
        Div(yLocal, yLocal, tmp, count);
    }

    outputQueueY.EnQue(yLocal);
    inputQueueX.FreeTensor(xLocal);
}

template <typename T>
__aicore__ inline void Tanh<T>::CopyOut(int64_t progress, int64_t currentNum, int64_t alignedNum)
{
    LocalTensor<T> yLocal = outputQueueY.DeQue<T>();
    int64_t offset = progress * ubLength_;
    if (currentNum == alignedNum) {
        DataCopy(outputGMY[offset], yLocal, static_cast<uint32_t>(currentNum));
    } else {
        DataCopyExtParams copyParams{1, static_cast<uint32_t>(currentNum * sizeof(T)), 0, 0, 0};
        DataCopyPad(outputGMY[offset], yLocal, copyParams);
    }
    outputQueueY.FreeTensor(yLocal);
}

template <typename T>
__aicore__ inline void Tanh<T>::Process()
{
    if (blockLength_ <= 0) {
        return;
    }
    int64_t loopCount = (blockLength_ + ubLength_ - 1) / ubLength_;
    for (int64_t i = 0; i < loopCount; ++i) {
        int64_t offset = i * ubLength_;
        int64_t currentNum = blockLength_ - offset;
        if (currentNum > ubLength_) {
            currentNum = ubLength_;
        }
        int64_t alignedNum = ((currentNum + alignElem_ - 1) / alignElem_) * alignElem_;
        CopyIn(i, currentNum, alignedNum);
        Compute(alignedNum);
        CopyOut(i, currentNum, alignedNum);
    }
}

} // namespace NsTanh
#endif // TANH_H
