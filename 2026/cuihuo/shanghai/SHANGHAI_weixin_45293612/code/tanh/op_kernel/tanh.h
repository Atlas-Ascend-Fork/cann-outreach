/*!
 * \file tanh.h
 * \brief Tanh 算子 kernel 类定义
 */

#ifndef TANH_H
#define TANH_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#if __has_include("adv_api/math/tanh.h")
#include "adv_api/math/tanh.h"
#else
#include "lib/math/tanh.h"
#endif
#include "tanh_tiling_data.h"
#include "tanh_tiling_key.h"

namespace NsTanh {

using namespace AscendC;

constexpr int32_t BUFFER_NUM = 2;
constexpr uint32_t COPY_ALIGNMENT = 32;
constexpr int64_t MIN_TANH_SCRATCH_ELEMENTS = 32;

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
    TBuf<QuePosition::VECCALC> tempBuffer;

    GlobalTensor<T> inputGMX;
    GlobalTensor<T> outputGMY;

    int64_t blockLength_ = 0;
    int64_t ubLength_ = 0;
};

template <typename T>
__aicore__ inline void Tanh<T>::Init(GM_ADDR x, GM_ADDR y, const TanhTilingData* tilingData)
{
    const int64_t blockOffset = static_cast<int64_t>(GetBlockIdx()) * tilingData->blockFactor;
    if (blockOffset >= tilingData->totalNum) {
        return;
    }

    const int64_t remaining = tilingData->totalNum - blockOffset;
    blockLength_ = remaining < tilingData->blockFactor ? remaining : tilingData->blockFactor;
    ubLength_ = tilingData->ubFactor;
    inputGMX.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x) + blockOffset, blockLength_);
    outputGMY.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(y) + blockOffset, blockLength_);
    pipe.InitBuffer(inputQueueX, BUFFER_NUM, ubLength_ * sizeof(T));
    pipe.InitBuffer(outputQueueY, BUFFER_NUM, ubLength_ * sizeof(T));

    // FP16 多用一块 FP32 缓冲区，保存转换后的输入。
    constexpr uint32_t scratchBytesPerElement = sizeof(T) == sizeof(half)
        ? 2 * sizeof(float)
        : sizeof(float);
    // Ascend C Tanh 的每个 FP32 临时张量至少需要 32 个元素。
    const int64_t scratchElements = ubLength_ < MIN_TANH_SCRATCH_ELEMENTS
        ? MIN_TANH_SCRATCH_ELEMENTS
        : ubLength_;
    pipe.InitBuffer(tempBuffer, scratchElements * scratchBytesPerElement);
}

template <typename T>
__aicore__ inline void Tanh<T>::CopyIn(int64_t progress, int64_t currentNum)
{
    LocalTensor<T> input = inputQueueX.AllocTensor<T>();
    const uint32_t bytes = static_cast<uint32_t>(currentNum * sizeof(T));
    if (bytes % COPY_ALIGNMENT == 0) {
        DataCopy(input, inputGMX[progress], static_cast<uint32_t>(currentNum));
    } else {
        const DataCopyExtParams copyParams{1, bytes, 0, 0, 0};
        const DataCopyPadExtParams<T> padParams{true, 0, 0, 0};
        DataCopyPad(input, inputGMX[progress], copyParams, padParams);
    }
    inputQueueX.EnQue(input);
}

template <typename T>
__aicore__ inline void Tanh<T>::Compute(int64_t currentNum)
{
    LocalTensor<T> input = inputQueueX.DeQue<T>();
    LocalTensor<T> output = outputQueueY.AllocTensor<T>();
    AscendC::Tanh(output, input, tempBuffer.Get<uint8_t>(), static_cast<uint32_t>(currentNum));
    outputQueueY.EnQue(output);
    inputQueueX.FreeTensor(input);
}

template <typename T>
__aicore__ inline void Tanh<T>::CopyOut(int64_t progress, int64_t currentNum)
{
    LocalTensor<T> output = outputQueueY.DeQue<T>();
    const uint32_t bytes = static_cast<uint32_t>(currentNum * sizeof(T));
    if (bytes % COPY_ALIGNMENT == 0) {
        DataCopy(outputGMY[progress], output, static_cast<uint32_t>(currentNum));
    } else {
        const DataCopyExtParams copyParams{1, bytes, 0, 0, 0};
        DataCopyPad(outputGMY[progress], output, copyParams);
    }
    outputQueueY.FreeTensor(output);
}

template <typename T>
__aicore__ inline void Tanh<T>::Process()
{
    for (int64_t offset = 0; offset < blockLength_;) {
        const int64_t remaining = blockLength_ - offset;
        const int64_t count = remaining < ubLength_ ? remaining : ubLength_;
        CopyIn(offset, count);
        Compute(count);
        CopyOut(offset, count);
        offset += count;
    }
}

} // namespace NsTanh
#endif // TANH_H
