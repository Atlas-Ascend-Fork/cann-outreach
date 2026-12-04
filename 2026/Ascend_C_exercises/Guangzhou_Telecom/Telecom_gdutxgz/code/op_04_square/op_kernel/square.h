/*!
 * \file square.h
 * \brief Square 算子 kernel 类定义
 *
 * 性能设计（Ascend 910B / arch22）：
 *   1. 双缓冲流水：预热第 0 块后，在当前 tile 计算前发射下一 tile 的 MTE2 搬运，
 *      并把上一 tile 的 MTE3 写回延后一拍，使 MTE2/Vector/MTE3 三段尽量重叠；
 *   2. 搬运快路径：blockFactor/ubFactor 由 host 侧按 512B 对齐，除全局尾块外
 *      所有 tile 长度均为 32B 整数倍，走无 padding 的 DataCopy；
 *      仅尾块长度非 32B 整数倍时回退 DataCopyPad；
 *   3. 计算：Mul(y, x, x) 同址连乘，单 tile 元素数受 host 侧 255 repeat 上限约束，
 *      一条 Vector 乘法指令完成一个 tile。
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
// UB block / DMA 最小对齐字节数；长度为其整数倍时走 DataCopy 快路径
constexpr int64_t UB_BLOCK_BYTES = 32;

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
    // 当前核负责的元素区间：[blockFactor * blockIdx, +blockLength_)
    int64_t gmOffset = tilingData->blockFactor * static_cast<int64_t>(AscendC::GetBlockIdx());
    int64_t remainderLength = tilingData->totalNum - gmOffset;
    if (remainderLength > tilingData->blockFactor) {
        blockLength_ = tilingData->blockFactor;
    } else if (remainderLength > 0) {
        blockLength_ = remainderLength;
    } else {
        blockLength_ = 0;
    }
    ubLength_ = tilingData->ubFactor;
    if (ubLength_ < 1) {
        ubLength_ = 1; // 避免零长度 InitBuffer；blockLength_<=0 时 Process 直接返回
    }

    inputGMX.SetGlobalBuffer((__gm__ T*)x + gmOffset, blockLength_);
    outputGMY.SetGlobalBuffer((__gm__ T*)y + gmOffset, blockLength_);

    // 输入、输出各双缓冲，共 4 份 ubFactor，与 host 侧 UB 预算一致
    pipe.InitBuffer(inputQueueX, BUFFER_NUM, ubLength_ * sizeof(T));
    pipe.InitBuffer(outputQueueY, BUFFER_NUM, ubLength_ * sizeof(T));
}

template <typename T>
__aicore__ inline void Square<T>::CopyIn(int64_t progress, int64_t currentNum)
{
    AscendC::LocalTensor<T> xLocal = inputQueueX.template AllocTensor<T>();
    int64_t byteCount = currentNum * static_cast<int64_t>(sizeof(T));
    if ((byteCount & (UB_BLOCK_BYTES - 1)) == 0) {
        // 主路径：512B 对齐地址 + 32B 整数倍长度，DataCopy 无 padding 开销
        AscendC::DataCopy(xLocal, inputGMX[progress * ubLength_], static_cast<uint32_t>(currentNum));
    } else {
        // 尾块：长度非 32B 整数倍，DataCopyPad 精确搬运
        AscendC::DataCopyExtParams copyParams;
        copyParams.blockCount = 1;
        copyParams.blockLen = static_cast<uint32_t>(byteCount);
        copyParams.srcStride = 0;
        copyParams.dstStride = 0;
        copyParams.rsv = 0;
        AscendC::DataCopyPad(xLocal, inputGMX[progress * ubLength_], copyParams, {false, 0, 0, static_cast<T>(0)});
    }
    inputQueueX.EnQue(xLocal);
}

template <typename T>
__aicore__ inline void Square<T>::Compute(int64_t currentNum)
{
    AscendC::LocalTensor<T> xLocal = inputQueueX.template DeQue<T>();
    AscendC::LocalTensor<T> yLocal = outputQueueY.template AllocTensor<T>();
    // y = x * x：Vector 乘法，两个源操作数指向同一块输入，实现同址连乘
    AscendC::Mul(yLocal, xLocal, xLocal, static_cast<int32_t>(currentNum));
    outputQueueY.template EnQue<T>(yLocal);
    inputQueueX.FreeTensor(xLocal);
}

template <typename T>
__aicore__ inline void Square<T>::CopyOut(int64_t progress, int64_t currentNum)
{
    AscendC::LocalTensor<T> yLocal = outputQueueY.template DeQue<T>();
    int64_t byteCount = currentNum * static_cast<int64_t>(sizeof(T));
    if ((byteCount & (UB_BLOCK_BYTES - 1)) == 0) {
        AscendC::DataCopy(outputGMY[progress * ubLength_], yLocal, static_cast<uint32_t>(currentNum));
    } else {
        AscendC::DataCopyExtParams copyParams;
        copyParams.blockCount = 1;
        copyParams.blockLen = static_cast<uint32_t>(byteCount);
        copyParams.srcStride = 0;
        copyParams.dstStride = 0;
        copyParams.rsv = 0;
        AscendC::DataCopyPad(outputGMY[progress * ubLength_], yLocal, copyParams);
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
    int64_t lastNum = blockLength_ - ubLength_ * (loopCount - 1);

    // 预热：先搬入第 0 块
    CopyIn(0, (loopCount == 1) ? lastNum : ubLength_);
    for (int64_t i = 0; i < loopCount; ++i) {
        int64_t curNum = (i == loopCount - 1) ? lastNum : ubLength_;
        // 计算当前块前先发射下一块的 MTE2，与当前 Vector 计算重叠
        if (i + 1 < loopCount) {
            int64_t nextNum = ((i + 1) == loopCount - 1) ? lastNum : ubLength_;
            CopyIn(i + 1, nextNum);
        }
        Compute(curNum);
        // 写回延后一拍：上一块 Vector 已完成，MTE3 发射不再阻塞标量流水
        if (i > 0) {
            CopyOut(i - 1, ubLength_);
        }
    }
    // 收尾：写回最后一块
    CopyOut(loopCount - 1, lastNum);
}

} // namespace NsSquare
#endif // SQUARE_H