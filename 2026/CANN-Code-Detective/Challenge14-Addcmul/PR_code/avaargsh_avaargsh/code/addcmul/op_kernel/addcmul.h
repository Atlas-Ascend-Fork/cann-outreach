/*!
 * \file addcmul.h
 * \brief Addcmul 算子 kernel 类定义
 */

#ifndef ADDCMUL_H
#define ADDCMUL_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "addcmul_tiling_data.h"
#include "addcmul_tiling_key.h"

namespace NsAddcmul {

using namespace AscendC;

constexpr int32_t BUFFER_NUM = 2;

template <typename T>
class Addcmul {
public:
    __aicore__ inline Addcmul(){};

    __aicore__ inline void Init(GM_ADDR input, GM_ADDR x1, GM_ADDR x2, GM_ADDR y, const AddcmulTilingData* tilingData);
    __aicore__ inline void Process();

private:
    __aicore__ inline void CopyIn(int64_t progress, int64_t currentNum);
    __aicore__ inline void CopyOut(int64_t progress, int64_t currentNum);
    __aicore__ inline void Compute(int64_t currentNum);

private:
    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueueX;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outputQueueY;

    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueueX1;
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueueX2;
    TBuf<QuePosition::VECCALC> x1FloatBuffer;
    TBuf<QuePosition::VECCALC> x2FloatBuffer;
    GlobalTensor<T> inputGMX1;
    GlobalTensor<T> inputGMX2;
    float value_ = 1.0f;
    GlobalTensor<T> inputGMX;
    GlobalTensor<T> outputGMY;

    int64_t blockLength_ = 0;
    int64_t ubLength_ = 0;
};

template <typename T>
__aicore__ inline void Addcmul<T>::Init(GM_ADDR input, GM_ADDR x1, GM_ADDR x2, GM_ADDR y, const AddcmulTilingData* tilingData)
{
    const int64_t offset = static_cast<int64_t>(GetBlockIdx()) * tilingData->blockFactor;
    const int64_t remaining = tilingData->totalNum - offset;
    blockLength_ = remaining <= 0 ? 0 :
        (remaining < tilingData->blockFactor ? remaining : tilingData->blockFactor);
    ubLength_ = tilingData->ubFactor;
    value_ = tilingData->value;
    if (blockLength_ == 0) {
        return;
    }
    inputGMX.SetGlobalBuffer((__gm__ T*)input + offset, blockLength_);
    inputGMX1.SetGlobalBuffer((__gm__ T*)x1 + offset, blockLength_);
    inputGMX2.SetGlobalBuffer((__gm__ T*)x2 + offset, blockLength_);
    outputGMY.SetGlobalBuffer((__gm__ T*)y + offset, blockLength_);
    pipe.InitBuffer(inputQueueX, BUFFER_NUM, ubLength_ * sizeof(T));
    pipe.InitBuffer(inputQueueX1, BUFFER_NUM, ubLength_ * sizeof(T));
    pipe.InitBuffer(inputQueueX2, BUFFER_NUM, ubLength_ * sizeof(T));
    pipe.InitBuffer(outputQueueY, BUFFER_NUM, ubLength_ * sizeof(T));
    if constexpr (sizeof(T) == sizeof(half)) {
        pipe.InitBuffer(x1FloatBuffer, ubLength_ * sizeof(float));
        pipe.InitBuffer(x2FloatBuffer, ubLength_ * sizeof(float));
    }
}

template <typename T>
__aicore__ inline void Addcmul<T>::CopyIn(int64_t progress, int64_t currentNum)
{
    auto input = inputQueueX.AllocTensor<T>();
    auto x1 = inputQueueX1.AllocTensor<T>();
    auto x2 = inputQueueX2.AllocTensor<T>();
    const DataCopyExtParams copy{1, static_cast<uint32_t>(currentNum * sizeof(T)), 0, 0, 0};
    const DataCopyPadExtParams<T> pad{false, 0, 0, 0};
    DataCopyPad(input, inputGMX[progress], copy, pad);
    DataCopyPad(x1, inputGMX1[progress], copy, pad);
    DataCopyPad(x2, inputGMX2[progress], copy, pad);
    inputQueueX.EnQue(input);
    inputQueueX1.EnQue(x1);
    inputQueueX2.EnQue(x2);
}

template <typename T>
__aicore__ inline void Addcmul<T>::Compute(int64_t currentNum)
{
    auto input = inputQueueX.DeQue<T>();
    auto x1 = inputQueueX1.DeQue<T>();
    auto x2 = inputQueueX2.DeQue<T>();
    auto y = outputQueueY.AllocTensor<T>();
    if constexpr (sizeof(T) == sizeof(half)) {
        auto x1Float = x1FloatBuffer.Get<float>();
        auto x2Float = x2FloatBuffer.Get<float>();
        Cast(x1Float, x1, RoundMode::CAST_NONE, currentNum);
        Cast(x2Float, x2, RoundMode::CAST_NONE, currentNum);
        if (value_ != 1.0f) {
            Muls(x1Float, x1Float, value_, currentNum);
        }
        Mul(x1Float, x1Float, x2Float, currentNum);
        // x2 的乘法输入已消费，可复用其 float32 缓冲承接 input。
        Cast(x2Float, input, RoundMode::CAST_NONE, currentNum);
        Add(x1Float, x2Float, x1Float, currentNum);
        Cast(y, x1Float, RoundMode::CAST_RINT, currentNum);
    } else {
        if (value_ == 1.0f) {
            Mul(y, x1, x2, currentNum);
        } else {
            Muls(y, x1, value_, currentNum);
            Mul(y, y, x2, currentNum);
        }
        Add(y, input, y, currentNum);
    }
    outputQueueY.EnQue(y);
    inputQueueX.FreeTensor(input);
    inputQueueX1.FreeTensor(x1);
    inputQueueX2.FreeTensor(x2);
}

template <typename T>
__aicore__ inline void Addcmul<T>::CopyOut(int64_t progress, int64_t currentNum)
{
    auto y = outputQueueY.DeQue<T>();
    const DataCopyExtParams copy{1, static_cast<uint32_t>(currentNum * sizeof(T)), 0, 0, 0};
    DataCopyPad(outputGMY[progress], y, copy);
    outputQueueY.FreeTensor(y);
}

template <typename T>
__aicore__ inline void Addcmul<T>::Process()
{
    for (int64_t offset = 0; offset < blockLength_; offset += ubLength_) {
        const int64_t remaining = blockLength_ - offset;
        const int64_t currentNum = remaining < ubLength_ ? remaining : ubLength_;
        CopyIn(offset, currentNum);
        Compute(currentNum);
        CopyOut(offset, currentNum);
    }
}

} // namespace NsAddcmul
#endif // ADDCMUL_H
