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

// 预取流水下存在连续 2 次 EnQue，depth 取 2；
// double buffer 由 InitBuffer 的 num 控制（两者独立）
constexpr int32_t BUFFER_DEPTH = 2;
constexpr int32_t BUFFER_NUM = 2;
constexpr int64_t DMA_ALIGN_BYTES = 32;

__aicore__ inline bool IsDmaAligned(int64_t bytes)
{
    return (bytes & (DMA_ALIGN_BYTES - 1)) == 0;
}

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
    __aicore__ inline int64_t TileNum(int64_t progress) const;

private:
    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFER_DEPTH> inputQueueX;
    TQue<QuePosition::VECOUT, BUFFER_DEPTH> outputQueueY;

    GlobalTensor<T> inputGMX;
    GlobalTensor<T> outputGMY;

    int64_t blockLength_ = 0;
    int64_t ubLength_ = 0;
};

template <typename T>
__aicore__ inline int64_t Square<T>::TileNum(int64_t progress) const
{
    int64_t remain = blockLength_ - ubLength_ * progress;
    return (remain > ubLength_) ? ubLength_ : remain;
}

template <typename T>
__aicore__ inline void Square<T>::Init(GM_ADDR x, GM_ADDR y, const SquareTilingData* tilingData)
{
    // 按核切分：第 blockIdx 个核处理 [blockIdx * blockFactor, ...) 区间
    int64_t blockIdx = static_cast<int64_t>(AscendC::GetBlockIdx());
    int64_t gmOffset = tilingData->blockFactor * blockIdx;
    int64_t remainderLength = tilingData->totalNum - gmOffset;
    blockLength_ = (remainderLength > tilingData->blockFactor) ? tilingData->blockFactor : remainderLength;
    if (blockLength_ < 0) {
        blockLength_ = 0;  // 尾部核无数据
    }
    ubLength_ = tilingData->ubFactor;

    inputGMX.SetGlobalBuffer(
        reinterpret_cast<__gm__ T*>(x) + gmOffset, static_cast<uint32_t>(blockLength_));
    outputGMY.SetGlobalBuffer(
        reinterpret_cast<__gm__ T*>(y) + gmOffset, static_cast<uint32_t>(blockLength_));

    if (blockLength_ > 0 && ubLength_ > 0) {
        pipe.InitBuffer(inputQueueX, BUFFER_NUM, static_cast<uint32_t>(ubLength_ * sizeof(T)));
        pipe.InitBuffer(outputQueueY, BUFFER_NUM, static_cast<uint32_t>(ubLength_ * sizeof(T)));
    }
}

template <typename T>
__aicore__ inline void Square<T>::CopyIn(int64_t progress, int64_t currentNum)
{
    AscendC::LocalTensor<T> xLocal = inputQueueX.template AllocTensor<T>();
    int64_t gmOffset = progress * ubLength_;
    int64_t bytes = currentNum * sizeof(T);
    if (IsDmaAligned(bytes)) {
        // 32B 对齐且 tile 起点为 512B 对齐：走纯 DMA 快路径，避免 DataCopyPad 的填充开销
        AscendC::DataCopy(xLocal, inputGMX[gmOffset], static_cast<uint32_t>(currentNum));
    } else {
        // 仅尾块可能非对齐，使用 DataCopyPad 自动补对齐
        AscendC::DataCopyExtParams copyParams;
        copyParams.blockCount = 1;
        copyParams.blockLen = static_cast<uint32_t>(bytes);
        copyParams.srcStride = 0;
        copyParams.dstStride = 0;
        copyParams.rsv = 0;
        AscendC::DataCopyPadExtParams<T> padParams{false, 0, 0, static_cast<T>(0)};
        AscendC::DataCopyPad(xLocal, inputGMX[gmOffset], copyParams, padParams);
    }
    inputQueueX.EnQue(xLocal);
}

template <typename T>
__aicore__ inline void Square<T>::Compute(int64_t currentNum)
{
    AscendC::LocalTensor<T> xLocal = inputQueueX.template DeQue<T>();
    AscendC::LocalTensor<T> yLocal = outputQueueY.template AllocTensor<T>();
    // y = x * x：Mul 的两个 source 同址（src0 == src1），float16/float32 均支持
    AscendC::Mul(yLocal, xLocal, xLocal, static_cast<int32_t>(currentNum));
    outputQueueY.template EnQue<T>(yLocal);
    inputQueueX.FreeTensor(xLocal);
}

template <typename T>
__aicore__ inline void Square<T>::CopyOut(int64_t progress, int64_t currentNum)
{
    AscendC::LocalTensor<T> yLocal = outputQueueY.template DeQue<T>();
    int64_t gmOffset = progress * ubLength_;
    int64_t bytes = currentNum * sizeof(T);
    if (IsDmaAligned(bytes)) {
        AscendC::DataCopy(outputGMY[gmOffset], yLocal, static_cast<uint32_t>(currentNum));
    } else {
        AscendC::DataCopyExtParams copyParams;
        copyParams.blockCount = 1;
        copyParams.blockLen = static_cast<uint32_t>(bytes);
        copyParams.srcStride = 0;
        copyParams.dstStride = 0;
        copyParams.rsv = 0;
        AscendC::DataCopyPad(outputGMY[gmOffset], yLocal, copyParams);
    }
    outputQueueY.FreeTensor(yLocal);
}

template <typename T>
__aicore__ inline void Square<T>::Process()
{
    if (blockLength_ <= 0 || ubLength_ <= 0) {
        return;
    }
    int64_t loopCount = (blockLength_ + ubLength_ - 1) / ubLength_;

    // 软件流水：预取第 0 块，循环内提前搬运 i+1、延后写回 i-1，
    // 使 MTE2 / Vector / MTE3 三条流水线重叠，隐藏访存延迟
    CopyIn(0, TileNum(0));
    for (int64_t i = 0; i < loopCount; ++i) {
        if (i + 1 < loopCount) {
            CopyIn(i + 1, TileNum(i + 1));
        }
        Compute(TileNum(i));
        if (i > 0) {
            CopyOut(i - 1, TileNum(i - 1));
        }
    }
    CopyOut(loopCount - 1, TileNum(loopCount - 1));
}

} // namespace NsSquare
#endif // SQUARE_H
