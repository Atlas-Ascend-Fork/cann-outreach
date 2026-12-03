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
// GM/UB 搬运最小对齐粒度（字节），与 tiling 侧 GetUbBlockSize 口径一致
constexpr int64_t DMA_ALIGN_BYTES = 32;

template <typename T>
class Square {
public:
    __aicore__ inline Square(){};

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, const SquareTilingData* tilingData);
    __aicore__ inline void Process();

private:
    __aicore__ inline bool IsAligned(int64_t offset, int64_t currentNum) const
    {
        return ((offset * static_cast<int64_t>(sizeof(T))) % DMA_ALIGN_BYTES == 0) &&
               ((currentNum * static_cast<int64_t>(sizeof(T))) % DMA_ALIGN_BYTES == 0);
    }
    __aicore__ inline int64_t TileNum(int64_t offset) const
    {
        int64_t remain = blockLength_ - offset;
        return (remain > ubLength_) ? ubLength_ : remain;
    }
    __aicore__ inline void CopyIn(int64_t offset, int64_t currentNum);
    __aicore__ inline void CopyOut(int64_t offset, int64_t currentNum);
    __aicore__ inline void Compute(int64_t currentNum);
    __aicore__ inline void ProcessTile(int64_t offset, int64_t currentNum);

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
    int64_t blockOffset = tilingData->blockFactor * AscendC::GetBlockIdx();
    int64_t remainderLength = tilingData->totalNum - blockOffset;
    blockLength_ = (remainderLength > tilingData->blockFactor) ? tilingData->blockFactor : remainderLength;
    if (blockLength_ < 0) {
        blockLength_ = 0;
    }
    // tiling 侧 ubFactor 已取到 UB 预算允许的最大值并做了 32B 对齐，
    // 此处不再做任何收缩，保证 InitBuffer 长度恒定对齐（尾核数据少时也只是 buffer 占用略大，无运行开销）
    ubLength_ = tilingData->ubFactor;

    inputGMX.SetGlobalBuffer((__gm__ T*)x + blockOffset, blockLength_);
    outputGMY.SetGlobalBuffer((__gm__ T*)y + blockOffset, blockLength_);

    if (ubLength_ <= 0) {
        return;
    }
    pipe.InitBuffer(inputQueueX, BUFFER_NUM, ubLength_ * sizeof(T));
    pipe.InitBuffer(outputQueueY, BUFFER_NUM, ubLength_ * sizeof(T));
}

template <typename T>
__aicore__ inline void Square<T>::CopyIn(int64_t offset, int64_t currentNum)
{
    AscendC::LocalTensor<T> xLocal = inputQueueX.template AllocTensor<T>();
    if (IsAligned(offset, currentNum)) {
        // 对齐块走无 padding 的 DataCopy 快路径
        AscendC::DataCopy(xLocal, inputGMX[offset], static_cast<int32_t>(currentNum));
    } else {
        AscendC::DataCopyExtParams copyParams;
        copyParams.blockCount = 1;
        copyParams.blockLen = static_cast<uint32_t>(currentNum * sizeof(T));
        copyParams.srcStride = 0;
        copyParams.dstStride = 0;
        copyParams.rsv = 0;
        AscendC::DataCopyPad(xLocal, inputGMX[offset], copyParams, {false, 0, 0, static_cast<T>(0)});
    }
    inputQueueX.EnQue(xLocal);
}

template <typename T>
__aicore__ inline void Square<T>::Compute(int64_t currentNum)
{
    AscendC::LocalTensor<T> xLocal = inputQueueX.template DeQue<T>();
    AscendC::LocalTensor<T> yLocal = outputQueueY.template AllocTensor<T>();
    // Vector Mul 同址连乘：y = x * x
    // src0 与 src1 复用同一块 LocalTensor，源操作数不额外申请 buffer
    AscendC::Mul(yLocal, xLocal, xLocal, static_cast<int32_t>(currentNum));
    outputQueueY.template EnQue<T>(yLocal);
    inputQueueX.FreeTensor(xLocal);
}

template <typename T>
__aicore__ inline void Square<T>::CopyOut(int64_t offset, int64_t currentNum)
{
    AscendC::LocalTensor<T> yLocal = outputQueueY.template DeQue<T>();
    if (IsAligned(offset, currentNum)) {
        AscendC::DataCopy(outputGMY[offset], yLocal, static_cast<int32_t>(currentNum));
    } else {
        AscendC::DataCopyExtParams copyParams;
        copyParams.blockCount = 1;
        copyParams.blockLen = static_cast<uint32_t>(currentNum * sizeof(T));
        copyParams.srcStride = 0;
        copyParams.dstStride = 0;
        copyParams.rsv = 0;
        AscendC::DataCopyPad(outputGMY[offset], yLocal, copyParams);
    }
    outputQueueY.FreeTensor(yLocal);
}

template <typename T>
__aicore__ inline void Square<T>::ProcessTile(int64_t offset, int64_t currentNum)
{
    CopyIn(offset, currentNum);
    Compute(currentNum);
    CopyOut(offset, currentNum);
}

template <typename T>
__aicore__ inline void Square<T>::Process()
{
    if (blockLength_ <= 0 || ubLength_ <= 0) {
        return;
    }
    // 单 tile：一次搬入搬出即可，省掉循环与预取分支
    if (blockLength_ <= ubLength_) {
        ProcessTile(0, blockLength_);
        return;
    }
    int64_t loopCount = (blockLength_ + ubLength_ - 1) / ubLength_;

    // 双缓冲流水：先预取第 0 块，循环内提前下发第 i+1 块的 GM->UB 搬运，
    // 使下一次 MTE2 与本次 Vector 计算重叠，而不是 CopyIn/Compute/CopyOut 串行
    CopyIn(0, TileNum(0));
    int64_t offset = 0;
    for (int64_t i = 0; i < loopCount; ++i) {
        int64_t nextOffset = offset + ubLength_;
        if (i + 1 < loopCount) {
            CopyIn(nextOffset, TileNum(nextOffset));
        }
        int64_t currentNum = TileNum(offset);
        Compute(currentNum);
        CopyOut(offset, currentNum);
        offset = nextOffset;
    }
}

} // namespace NsSquare
#endif // SQUARE_H
