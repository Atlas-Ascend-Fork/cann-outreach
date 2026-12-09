/*!
 * \file tanh.h
 * \brief Tanh 算子 kernel 类定义
 */

#ifndef TANH_H
#define TANH_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "tanh_tiling_data.h"
#include "tanh_tiling_key.h"

namespace NsTanh {

using namespace AscendC;

constexpr int32_t BUFFER_NUM = 2;
constexpr float TANH_CLIP_MAX = 8.8f;
constexpr float TANH_CLIP_MIN = -8.8f;

template <typename T>
class Tanh {
public:
    __aicore__ inline Tanh(){};

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, const TanhTilingData* tilingData);
    __aicore__ inline void Process();

private:
    __aicore__ inline void CopyIn(int64_t progress, int64_t currentNum);
    __aicore__ inline void CopyOut(int64_t progress, int64_t currentNum);
    __aicore__ inline void Compute(int64_t currentNum);

private:
    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueueX;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outputQueueY;
    TBuf<TPosition::VECCALC> tempBuf_;

    GlobalTensor<T> inputGMX;
    GlobalTensor<T> outputGMY;

    int64_t blockLength_ = 0;
    int64_t ubLength_ = 0;
};

template <typename T>
__aicore__ inline void Tanh<T>::Init(GM_ADDR x, GM_ADDR y, const TanhTilingData* tilingData)
{
    int64_t blockIdx = AscendC::GetBlockIdx();
    int64_t remainderLength = tilingData->totalNum - tilingData->blockFactor * blockIdx;
    if (remainderLength > tilingData->blockFactor) {
        blockLength_ = tilingData->blockFactor;
    } else if (remainderLength > 0) {
        blockLength_ = remainderLength;
    } else {
        blockLength_ = 0;
    }
    ubLength_ = tilingData->ubFactor;
    if (ubLength_ > blockLength_) {
        ubLength_ = blockLength_;
    }
    if (ubLength_ <= 0) {
        blockLength_ = 0;
        return;
    }

    int64_t offset = tilingData->blockFactor * blockIdx;
    inputGMX.SetGlobalBuffer((__gm__ T*)x + offset, blockLength_);
    outputGMY.SetGlobalBuffer((__gm__ T*)y + offset, blockLength_);

    pipe.InitBuffer(inputQueueX, BUFFER_NUM, ubLength_ * sizeof(T));
    pipe.InitBuffer(outputQueueY, BUFFER_NUM, ubLength_ * sizeof(T));
    // float 计算需要 1 份 float 临时空间；half 需要 2 份（转换 + 计算）
    uint32_t tempNum = (sizeof(T) == sizeof(float)) ? 1U : 2U;
    pipe.InitBuffer(tempBuf_, ubLength_ * sizeof(float) * tempNum);
}

template <typename T>
__aicore__ inline void Tanh<T>::CopyIn(int64_t progress, int64_t currentNum)
{
    LocalTensor<T> xLocal = inputQueueX.template AllocTensor<T>();
    DataCopyExtParams copyParams;
    copyParams.blockCount = 1;
    copyParams.blockLen = static_cast<uint32_t>(currentNum * sizeof(T));
    copyParams.srcStride = 0;
    copyParams.dstStride = 0;
    copyParams.rsv = 0;
    DataCopyPadExtParams<T> padParams{false, 0, 0, static_cast<T>(0)};
    DataCopyPad(xLocal, inputGMX[progress * ubLength_], copyParams, padParams);
    inputQueueX.EnQue(xLocal);
}

template <typename T>
__aicore__ inline void Tanh<T>::CopyOut(int64_t progress, int64_t currentNum)
{
    LocalTensor<T> yLocal = outputQueueY.template DeQue<T>();
    DataCopyExtParams copyParams;
    copyParams.blockCount = 1;
    copyParams.blockLen = static_cast<uint32_t>(currentNum * sizeof(T));
    copyParams.srcStride = 0;
    copyParams.dstStride = 0;
    copyParams.rsv = 0;
    DataCopyPad(outputGMY[progress * ubLength_], yLocal, copyParams);
    outputQueueY.FreeTensor(yLocal);
}

template <typename T>
__aicore__ inline void Tanh<T>::Compute(int64_t currentNum)
{
    LocalTensor<T> xLocal = inputQueueX.template DeQue<T>();
    LocalTensor<T> yLocal = outputQueueY.template AllocTensor<T>();
    LocalTensor<float> temp = tempBuf_.Get<float>();

    int32_t count = static_cast<int32_t>(currentNum);
    if constexpr (sizeof(T) == sizeof(float)) {
        // tanh(x) = (e^(2x) - 1) / (e^(2x) + 1)，先截断到 [-8.8, 8.8] 防止 exp 溢出
        Mins(temp, xLocal, TANH_CLIP_MAX, count);
        Maxs(temp, temp, TANH_CLIP_MIN, count);
        Muls(temp, temp, 2.0f, count);
        Exp(temp, temp, count);
        Adds(yLocal, temp, -1.0f, count);
        Adds(temp, temp, 1.0f, count);
        Div(yLocal, yLocal, temp, count);
    } else {
        // half：转 float 计算后再转回，保证精度
        LocalTensor<float> clip = temp[ubLength_];
        Cast(temp, xLocal, RoundMode::CAST_NONE, static_cast<uint32_t>(currentNum));
        Mins(clip, temp, TANH_CLIP_MAX, count);
        Maxs(clip, clip, TANH_CLIP_MIN, count);
        Muls(clip, clip, 2.0f, count);
        Exp(clip, clip, count);
        Adds(temp, clip, -1.0f, count);
        Adds(clip, clip, 1.0f, count);
        Div(temp, temp, clip, count);
        Cast(yLocal, temp, RoundMode::CAST_NONE, static_cast<uint32_t>(currentNum));
    }

    outputQueueY.EnQue(yLocal);
    inputQueueX.FreeTensor(xLocal);
}

template <typename T>
__aicore__ inline void Tanh<T>::Process()
{
    int64_t loopCount = (blockLength_ + ubLength_ - 1) / ubLength_;
    for (int64_t i = 0; i < loopCount; i++) {
        int64_t currentNum = (i == (loopCount - 1)) ? (blockLength_ - ubLength_ * i) : ubLength_;
        CopyIn(i, currentNum);
        Compute(currentNum);
        CopyOut(i, currentNum);
    }
}

} // namespace NsTanh
#endif // TANH_H
