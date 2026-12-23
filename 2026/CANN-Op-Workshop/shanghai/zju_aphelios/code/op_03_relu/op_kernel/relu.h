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
    __aicore__ inline void CopyIn(int64_t progress, int64_t currentNum);
    __aicore__ inline void CopyOut(int64_t progress, int64_t currentNum);
    __aicore__ inline void Compute(int64_t currentNum);

private:
    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueueX;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outputQueueY;

    GlobalTensor<T> inputGMX;
    GlobalTensor<T> outputGMY;

    int64_t blockLength_ = 0;
    int64_t ubLength_ = 0;
};

// Ascend C Kernel：Global Memory -> UB -> ReLU -> Global Memory。
// 仍使用模板的 3 字段 ReluTilingData，不修改 relu.cpp 的入口。
template <typename T>
__aicore__ inline void Relu<T>::Init(GM_ADDR x, GM_ADDR y, const ReluTilingData* tilingData)
{
    const int64_t blockFactor = tilingData->blockFactor;
    const int64_t coreOffset = static_cast<int64_t>(GetBlockIdx()) * blockFactor;
    const int64_t remaining = tilingData->totalNum - coreOffset;
    blockLength_ = remaining > blockFactor ? blockFactor : remaining;
    if (blockLength_ < 0) {
        blockLength_ = 0;
    }

    // 不信任过大的 ubFactor（空工程的独立 Kernel UT 用 92160）。
    // 在真正 Host Tiling 下，ubFactor = 1024。
    constexpr int64_t MAX_TILE = 1024;
    ubLength_ = tilingData->ubFactor;
    if (ubLength_ <= 0 || ubLength_ > MAX_TILE) {
        ubLength_ = MAX_TILE;
    }

    inputGMX.SetGlobalBuffer((__gm__ T*)x + coreOffset, blockLength_);
    outputGMY.SetGlobalBuffer((__gm__ T*)y + coreOffset, blockLength_);

    // 双缓冲：VECIN 和 VECOUT 各保留两份 LocalTensor。
    pipe.InitBuffer(inputQueueX, BUFFER_NUM, ubLength_ * sizeof(T));
    pipe.InitBuffer(outputQueueY, BUFFER_NUM, ubLength_ * sizeof(T));
}

template <typename T>
__aicore__ inline void Relu<T>::CopyIn(int64_t progress, int64_t currentNum)
{
    LocalTensor<T> xLocal = inputQueueX.AllocTensor<T>();
    DataCopy(xLocal, inputGMX[progress * ubLength_],
             static_cast<uint32_t>(currentNum));
    inputQueueX.EnQue(xLocal);
}

template <typename T>
__aicore__ inline void Relu<T>::Compute(int64_t currentNum)
{
    LocalTensor<T> xLocal = inputQueueX.DeQue<T>();
    LocalTensor<T> yLocal = outputQueueY.AllocTensor<T>();

    // y = max(x, 0)
    AscendC::Relu(yLocal, xLocal, static_cast<int32_t>(currentNum));

    outputQueueY.EnQue(yLocal);
    inputQueueX.FreeTensor(xLocal);
}

template <typename T>
__aicore__ inline void Relu<T>::CopyOut(int64_t progress, int64_t currentNum)
{
    LocalTensor<T> yLocal = outputQueueY.DeQue<T>();
    DataCopy(outputGMY[progress * ubLength_], yLocal,
             static_cast<uint32_t>(currentNum));
    outputQueueY.FreeTensor(yLocal);
}

template <typename T>
__aicore__ inline void Relu<T>::Process()
{
    // 各 Core 仅处理本核数据；最后一块允许不足一整 Tile。
    for (int64_t progress = 0; progress * ubLength_ < blockLength_; ++progress) {
        const int64_t offset = progress * ubLength_;
        const int64_t remaining = blockLength_ - offset;
        const int64_t currentNum = (remaining < ubLength_) ? remaining : ubLength_;
        CopyIn(progress, currentNum);
        Compute(currentNum);
        CopyOut(progress, currentNum);
    }
}

} // namespace NsRelu
#endif // RELU_H
