/*!
 * \file relu.h
 * \brief Relu 算子 kernel 类定义
 */

#ifndef RELU_H
#define RELU_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "relu_tiling_data.h"
#include "relu_tiling_key.h"

namespace NsRelu {

using namespace AscendC;

constexpr int32_t BUFFER_NUM = 2;

template <typename T>
class Relu {
public:
    __aicore__ inline Relu(){};

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, const ReluTilingData* tilingData);
    __aicore__ inline void Process();

private:
    __aicore__ inline void CopyIn(int64_t offset, int64_t currentNum);
    __aicore__ inline void CopyOut(int64_t offset, int64_t currentNum);
    __aicore__ inline void Compute(int64_t currentNum);

private:
    TPipe pipe;
    TQue<QuePosition::VECIN, 0> inputQueueX;
    TQue<QuePosition::VECOUT, 0> outputQueueY;
    LocalTensor<T> xLocal_;
    LocalTensor<T> yLocal_;

    GlobalTensor<T> inputGMX;
    GlobalTensor<T> outputGMY;

    int64_t blockLength_ = 0;
    int64_t ubLength_ = 0;
};

template <typename T>
__aicore__ inline void Relu<T>::Init(GM_ADDR x, GM_ADDR y, const ReluTilingData* tilingData)
{
    const int64_t start = tilingData->blockFactor * static_cast<int64_t>(GetBlockIdx());
    const int64_t remaining = tilingData->totalNum - start;
    blockLength_ = remaining < tilingData->blockFactor ? remaining : tilingData->blockFactor;
    ubLength_ = tilingData->ubFactor;
    if (blockLength_ <= 0 || ubLength_ <= 0) {
        blockLength_ = 0;
        return;
    }
    inputGMX.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x) + start, blockLength_);
    outputGMY.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(y) + start, blockLength_);
    const int32_t buffers = blockLength_ <= ubLength_ ? 1 : BUFFER_NUM;
    const uint32_t bufferBytes = static_cast<uint32_t>(ubLength_ * sizeof(T) + 256);
    pipe.InitBuffer(inputQueueX, buffers, bufferBytes);
    pipe.InitBuffer(outputQueueY, buffers, bufferBytes);
}

template <typename T>
__aicore__ inline void Relu<T>::CopyIn(int64_t offset, int64_t currentNum)
{
    inputQueueX.template AllocTensor<T>(xLocal_);
    const uint32_t count = static_cast<uint32_t>(currentNum);
    if (count % (32 / sizeof(T)) == 0) {
        DataCopy(xLocal_, inputGMX[offset], count);
    } else {
        DataCopyExtParams copy{1, static_cast<uint32_t>(currentNum * sizeof(T)), 0, 0, 0};
        DataCopyPadExtParams<T> pad{false, 0, 0, static_cast<T>(0)};
        DataCopyPad(xLocal_, inputGMX[offset], copy, pad);
    }
    inputQueueX.EnQue(xLocal_);
}

template <typename T>
__aicore__ inline void Relu<T>::Compute(int64_t currentNum)
{
    inputQueueX.template DeQue<T>(xLocal_);
    outputQueueY.template AllocTensor<T>(yLocal_);
    constexpr uint32_t repeatElements = 256 / sizeof(T);
    const uint32_t count = static_cast<uint32_t>(currentNum);
    if (count % repeatElements == 0 && count / repeatElements <= 255) {
        Maxs(yLocal_, xLocal_, static_cast<T>(0), static_cast<uint64_t>(repeatElements),
             static_cast<uint8_t>(count / repeatElements), {1, 1, 8, 8});
    } else {
        Maxs(yLocal_, xLocal_, static_cast<T>(0), static_cast<int32_t>(count));
    }
    outputQueueY.EnQue(yLocal_);
    inputQueueX.FreeTensor(xLocal_);
}

template <typename T>
__aicore__ inline void Relu<T>::CopyOut(int64_t offset, int64_t currentNum)
{
    outputQueueY.template DeQue<T>(yLocal_);
    const uint32_t count = static_cast<uint32_t>(currentNum);
    if (count % (32 / sizeof(T)) == 0) {
        DataCopy(outputGMY[offset], yLocal_, count);
    } else {
        DataCopyExtParams copy{1, static_cast<uint32_t>(currentNum * sizeof(T)), 0, 0, 0};
        DataCopyPad(outputGMY[offset], yLocal_, copy);
    }
    outputQueueY.FreeTensor(yLocal_);
}

template <typename T>
__aicore__ inline void Relu<T>::Process()
{
    if (blockLength_ == 0) {
        return;
    }
    if (blockLength_ <= ubLength_) {
        CopyIn(0, blockLength_);
        Compute(blockLength_);
        CopyOut(0, blockLength_);
        return;
    }
    const int64_t fullTiles = blockLength_ / ubLength_;
    int64_t offset = 0;
    for (int64_t i = 0; i < fullTiles; ++i) {
        CopyIn(offset, ubLength_);
        Compute(ubLength_);
        CopyOut(offset, ubLength_);
        offset += ubLength_;
    }
    const int64_t tail = blockLength_ - offset;
    if (tail > 0) {
        CopyIn(offset, tail);
        Compute(tail);
        CopyOut(offset, tail);
    }
}

} // namespace NsRelu
#endif // RELU_H
