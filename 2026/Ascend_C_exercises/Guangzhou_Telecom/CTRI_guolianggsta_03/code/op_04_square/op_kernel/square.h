/*!
 * \file square.h
 * \brief Square 算子 kernel 类定义
 */

#ifndef SQUARE_H
#define SQUARE_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "square_tiling_data.h"
#include "square_tiling_key.h"

namespace NsSquare {

using namespace AscendC;

constexpr int32_t BUFFER_NUM = SQUARE_BUFFER_NUM;
constexpr int32_t UB_BLOCK_SIZE = 32;

template <typename T>
class Square {
public:
    __aicore__ inline Square(){};

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, const SquareTilingData* tilingData);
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

template <typename T>
__aicore__ inline void Square<T>::Init(GM_ADDR x, GM_ADDR y, const SquareTilingData* tilingData)
{
    const int64_t blockOffset = static_cast<int64_t>(GetBlockIdx()) * tilingData->blockFactor;
    int64_t remaining = tilingData->totalNum - blockOffset;
    if (remaining < 0) {
        remaining = 0;
    }
    // 最后一个核的实际数据量可能小于 blockFactor
    blockLength_ = (remaining < tilingData->blockFactor) ? remaining : tilingData->blockFactor;
    ubLength_ = tilingData->ubFactor;
    if (ubLength_ <= 0) {
        ubLength_ = UB_BLOCK_SIZE / static_cast<int64_t>(sizeof(T));
    }

    inputGMX.SetGlobalBuffer((__gm__ T*)x + blockOffset, blockLength_);
    outputGMY.SetGlobalBuffer((__gm__ T*)y + blockOffset, blockLength_);

    pipe.InitBuffer(inputQueueX, BUFFER_NUM, ubLength_ * sizeof(T));
    pipe.InitBuffer(outputQueueY, BUFFER_NUM, ubLength_ * sizeof(T));
}

template <typename T>
__aicore__ inline void Square<T>::CopyIn(int64_t progress, int64_t currentNum)
{
    LocalTensor<T> xLocal = inputQueueX.AllocTensor<T>();
    const uint32_t copyBytes = static_cast<uint32_t>(currentNum * sizeof(T));
    if (copyBytes % UB_BLOCK_SIZE == 0) {
        // 地址与长度均 32B 对齐：走无 pad 开销的 DataCopy 快路径
        DataCopy(xLocal, inputGMX[progress], static_cast<uint32_t>(currentNum));
    } else {
        DataCopyExtParams copyParams{1, copyBytes, 0, 0, 0};
        DataCopyPadExtParams<T> padParams{false, 0, 0, static_cast<T>(0)};
        DataCopyPad(xLocal, inputGMX[progress], copyParams, padParams);
    }
    inputQueueX.EnQue(xLocal);
}

template <typename T>
__aicore__ inline void Square<T>::Compute(int64_t currentNum)
{
    LocalTensor<T> xLocal = inputQueueX.DeQue<T>();
    LocalTensor<T> yLocal = outputQueueY.AllocTensor<T>();

    // y = x * x，同址连乘
    Mul(yLocal, xLocal, xLocal, static_cast<int32_t>(currentNum));

    outputQueueY.EnQue(yLocal);
    inputQueueX.FreeTensor(xLocal);
}

template <typename T>
__aicore__ inline void Square<T>::CopyOut(int64_t progress, int64_t currentNum)
{
    LocalTensor<T> yLocal = outputQueueY.DeQue<T>();
    const uint32_t copyBytes = static_cast<uint32_t>(currentNum * sizeof(T));
    if (copyBytes % UB_BLOCK_SIZE == 0) {
        DataCopy(outputGMY[progress], yLocal, static_cast<uint32_t>(currentNum));
    } else {
        DataCopyExtParams copyParams{1, copyBytes, 0, 0, 0};
        DataCopyPad(outputGMY[progress], yLocal, copyParams);
    }
    outputQueueY.FreeTensor(yLocal);
}

template <typename T>
__aicore__ inline void Square<T>::Process()
{
    if (blockLength_ <= 0) {
        return;
    }
    // 主体：按 ubLength_ 等分的整块，全部 32B 对齐，走 DataCopy 快路径。
    const int64_t fullChunks = blockLength_ / ubLength_;
    for (int64_t i = 0; i < fullChunks; ++i) {
        const int64_t progress = i * ubLength_;
        CopyIn(progress, ubLength_);
        Compute(ubLength_);
        CopyOut(progress, ubLength_);
    }
    // 尾块单独处理，不纳入双缓冲流水，避免打断主体节奏。
    const int64_t tailNum = blockLength_ - fullChunks * ubLength_;
    if (tailNum > 0) {
        const int64_t progress = fullChunks * ubLength_;
        CopyIn(progress, tailNum);
        Compute(tailNum);
        CopyOut(progress, tailNum);
    }
}

} // namespace NsSquare
#endif // SQUARE_H
