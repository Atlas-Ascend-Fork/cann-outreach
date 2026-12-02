/*!
 * \file leakyrelu.h
 * \brief Leakyrelu 算子 kernel 类定义
 */

#ifndef LEAKYRELU_H
#define LEAKYRELU_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "leakyrelu_tiling_data.h"
#include "leakyrelu_tiling_key.h"

namespace NsLeakyrelu {

using namespace AscendC;

constexpr int32_t BUFFER_NUM = 1;

template <typename T>
class Leakyrelu {
public:
    __aicore__ inline Leakyrelu() = default;

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, const LeakyreluTilingData* tilingData);
    __aicore__ inline void Process();

private:
    __aicore__ inline void CopyIn(int64_t offset, int32_t count);
    __aicore__ inline void CopyOut(int64_t offset, int32_t count);
    __aicore__ inline void Compute(int32_t count);

    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueueX;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outputQueueY;
    TBuf<QuePosition::VECCALC> floatInputBuffer;
    TBuf<QuePosition::VECCALC> floatOutputBuffer;

    GlobalTensor<T> inputGMX;
    GlobalTensor<T> outputGMY;

    int64_t blockLength_ = 0;
    int32_t ubLength_ = 0;
    float negativeSlope_ = 0.01f;
};

template <typename T>
__aicore__ inline void Leakyrelu<T>::Init(GM_ADDR x, GM_ADDR y, const LeakyreluTilingData* tilingData)
{
    const int64_t offset = GetBlockIdx() * tilingData->blockFactor;
    const int64_t remaining = tilingData->totalNum - offset;
    blockLength_ = remaining < tilingData->blockFactor ? remaining : tilingData->blockFactor;
    ubLength_ = static_cast<int32_t>(tilingData->ubFactor);
    negativeSlope_ = tilingData->negativeSlope;
    if (blockLength_ <= 0) {
        return;
    }

    inputGMX.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x) + offset, blockLength_);
    outputGMY.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(y) + offset, blockLength_);
    pipe.InitBuffer(inputQueueX, BUFFER_NUM, ubLength_ * sizeof(T));
    pipe.InitBuffer(outputQueueY, BUFFER_NUM, ubLength_ * sizeof(T));
    if constexpr (IsSameType<T, half>::value) {
        pipe.InitBuffer(floatInputBuffer, ubLength_ * sizeof(float));
        pipe.InitBuffer(floatOutputBuffer, ubLength_ * sizeof(float));
    }
}

template <typename T>
__aicore__ inline void Leakyrelu<T>::CopyIn(int64_t offset, int32_t count)
{
    LocalTensor<T> x = inputQueueX.AllocTensor<T>();
    const DataCopyExtParams copy{1, static_cast<uint32_t>(count * sizeof(T)), 0, 0, 0};
    const DataCopyPadExtParams<T> pad{false, 0, 0, 0};
    DataCopyPad(x, inputGMX[offset], copy, pad);
    inputQueueX.EnQue(x);
}

template <typename T>
__aicore__ inline void Leakyrelu<T>::Compute(int32_t count)
{
    LocalTensor<T> x = inputQueueX.DeQue<T>();
    LocalTensor<T> y = outputQueueY.AllocTensor<T>();
    if constexpr (IsSameType<T, half>::value) {
        // 保持属性的 float 精度，输出时再舍入到 half。
        LocalTensor<float> xFloat = floatInputBuffer.Get<float>();
        LocalTensor<float> yFloat = floatOutputBuffer.Get<float>();
        Cast(xFloat, x, RoundMode::CAST_NONE, count);
        PipeBarrier<PIPE_V>();
        AscendC::LeakyRelu(yFloat, xFloat, negativeSlope_, count);
        PipeBarrier<PIPE_V>();
        Cast(y, yFloat, RoundMode::CAST_RINT, count);
    } else {
        AscendC::LeakyRelu(y, x, negativeSlope_, count);
    }
    outputQueueY.EnQue(y);
    inputQueueX.FreeTensor(x);
}

template <typename T>
__aicore__ inline void Leakyrelu<T>::CopyOut(int64_t offset, int32_t count)
{
    LocalTensor<T> y = outputQueueY.DeQue<T>();
    const DataCopyExtParams copy{1, static_cast<uint32_t>(count * sizeof(T)), 0, 0, 0};
    DataCopyPad(outputGMY[offset], y, copy);
    outputQueueY.FreeTensor(y);
}

template <typename T>
__aicore__ inline void Leakyrelu<T>::Process()
{
    for (int64_t offset = 0; offset < blockLength_; offset += ubLength_) {
        const int64_t remaining = blockLength_ - offset;
        const int32_t count = remaining < ubLength_ ? static_cast<int32_t>(remaining) : ubLength_;
        CopyIn(offset, count);
        Compute(count);
        CopyOut(offset, count);
    }
}

} // namespace NsLeakyrelu
#endif // LEAKYRELU_H
