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

constexpr int32_t BUFFER_NUM = 2;
constexpr int32_t ALIGN_BYTES = 32;   // DMA 最低对齐粒度（DataCopy 要求 32B 对齐）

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
    __aicore__ inline int64_t TileNumAt(int64_t index) const;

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
    int64_t blockIdx = static_cast<int64_t>(GetBlockIdx());
    int64_t gmOffset = blockIdx * tilingData->blockFactor;
    blockLength_ = tilingData->totalNum - gmOffset;
    if (blockLength_ > tilingData->blockFactor) {
        blockLength_ = tilingData->blockFactor;
    }
    if (blockLength_ < 0) {
        blockLength_ = 0;
    }
    ubLength_ = tilingData->ubFactor;

    inputGMX.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x) + gmOffset, blockLength_);
    outputGMY.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(y) + gmOffset, blockLength_);

    pipe.InitBuffer(inputQueueX, static_cast<uint8_t>(BUFFER_NUM), static_cast<uint32_t>(ubLength_ * sizeof(T)));
    pipe.InitBuffer(outputQueueY, static_cast<uint8_t>(BUFFER_NUM), static_cast<uint32_t>(ubLength_ * sizeof(T)));
}

template <typename T>
__aicore__ inline int64_t Square<T>::TileNumAt(int64_t index) const
{
    int64_t left = blockLength_ - index * ubLength_;
    return left < ubLength_ ? left : ubLength_;
}

template <typename T>
__aicore__ inline void Square<T>::CopyIn(int64_t progress, int64_t currentNum)
{
    LocalTensor<T> xLocal = inputQueueX.AllocTensor<T>();
    constexpr int64_t alignElems = static_cast<int64_t>(ALIGN_BYTES) / static_cast<int64_t>(sizeof(T));
    if (progress % alignElems == 0 && currentNum % alignElems == 0) {
        // 全对齐快路径：主体 tile 走无 pad 描述符开销的 DataCopy
        DataCopy(xLocal, inputGMX[progress], static_cast<uint32_t>(currentNum));
    } else {
        // 仅非对齐尾块走 DataCopyPad
        DataCopyExtParams copyParams{1, static_cast<uint32_t>(currentNum * sizeof(T)), 0, 0, 0};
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
    // y = x * x（同一源操作数连乘）
    Mul(yLocal, xLocal, xLocal, static_cast<int32_t>(currentNum));
    outputQueueY.EnQue(yLocal);
    inputQueueX.FreeTensor(xLocal);
}

template <typename T>
__aicore__ inline void Square<T>::CopyOut(int64_t progress, int64_t currentNum)
{
    LocalTensor<T> yLocal = outputQueueY.DeQue<T>();
    constexpr int64_t alignElems = static_cast<int64_t>(ALIGN_BYTES) / static_cast<int64_t>(sizeof(T));
    if (progress % alignElems == 0 && currentNum % alignElems == 0) {
        // 全对齐快路径
        DataCopy(outputGMY[progress], yLocal, static_cast<uint32_t>(currentNum));
    } else {
        DataCopyExtParams copyParams{1, static_cast<uint32_t>(currentNum * sizeof(T)), 0, 0, 0};
        DataCopyPad(outputGMY[progress], yLocal, copyParams);
    }
    outputQueueY.FreeTensor(yLocal);
}

template <typename T>
__aicore__ inline void Square<T>::Process()
{
    if (blockLength_ <= 0 || ubLength_ <= 0) {
        return;
    }
    const int64_t loopNum = (blockLength_ + ubLength_ - 1) / ubLength_;
    // 软件流水：先预取首个 tile；主循环中先发起下一 tile 的 MTE2，
    // 再计算当前 tile，使 MTE2 与 Vector 重叠（双缓冲 ping-pong）。
    CopyIn(0, TileNumAt(0));
    for (int64_t i = 0; i < loopNum; ++i) {
        if (i + 1 < loopNum) {
            CopyIn((i + 1) * ubLength_, TileNumAt(i + 1));
        }
        Compute(TileNumAt(i));
        CopyOut(i * ubLength_, TileNumAt(i));
    }
}

} // namespace NsSquare
#endif // SQUARE_H