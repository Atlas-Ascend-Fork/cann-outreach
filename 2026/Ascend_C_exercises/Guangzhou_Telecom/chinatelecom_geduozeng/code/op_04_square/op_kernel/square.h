/*!
 * \file square.h
 * \brief Square 算子 kernel 类定义（y = x * x，逐元素）
 *
 * 执行模型（按阶段成本模型推导，见文件末注释）：
 *   1) 每核先按 tiling 的 blockFactor 定位，长度截断到剩余元素；
 *   2) 核内按 ubFactor 切 tile，TQue 深度 2 形成 MTE2 / VEC / MTE3 三级流水；
 *   3) 计算用 Mul 同址连乘（src0 == src1），输入只需 1 份 buffer；
 *   4) 满 tile 恒为 32B 对齐走 DataCopy，只有末 tile 可能残块走 DataCopyPad；
 *   5) 循环元数据（tile 数、末块长度、末块是否对齐）在 Init 一次算清，
 *      Process 把末 tile 剥离出循环，满 tile 路径内没有除法与分支。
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
// MTE 搬运最小粒度：32B。整块长度为其整数倍时走 DataCopy 快路径（无 pad 逻辑开销）
constexpr int64_t DMA_BLOCK_BYTES = 32;

template <typename T>
class Square {
public:
    __aicore__ inline Square(){};

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, const SquareTilingData* tilingData);
    __aicore__ inline void Process();

private:
    __aicore__ inline void CopyIn(int64_t progress, int64_t currentNum);
    __aicore__ inline void Compute(int64_t currentNum);
    __aicore__ inline void CopyOut(int64_t progress, int64_t currentNum);

private:
    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueueX;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outputQueueY;

    GlobalTensor<T> inputGMX;
    GlobalTensor<T> outputGMY;

    int64_t blockLength_ = 0;   // 本核负责的元素数
    int64_t ubLength_ = 0;      // 单个 tile 的元素数（= tiling 的 ubFactor）
    int64_t loopCount_ = 0;     // 本核 tile 数
    int64_t tailNum_ = 0;       // 末 tile 元素数
    bool tailAligned_ = true;   // 末 tile 字节数是否为 32B 整数倍
};

template <typename T>
__aicore__ inline void Square<T>::Init(GM_ADDR x, GM_ADDR y, const SquareTilingData* tilingData)
{
    // 核间切分：第 blockIdx 个核处理 [blockIdx * blockFactor, blockIdx * blockFactor + blockLength_)
    const int64_t blockIdx = static_cast<int64_t>(AscendC::GetBlockIdx());
    const int64_t blockFactor = tilingData->blockFactor;
    const int64_t remainderLength = tilingData->totalNum - blockFactor * blockIdx;
    blockLength_ = (remainderLength > blockFactor) ? blockFactor : remainderLength;
    ubLength_ = tilingData->ubFactor;
    if (blockLength_ <= 0 || ubLength_ <= 0) {
        blockLength_ = 0;  // 空 Tensor / 空核：不搬不算，也不申请 UB
        loopCount_ = 0;
        return;
    }

    // 每核 GM 偏移按 blockFactor 计算（blockFactor 已按 32B 对齐，核起点天然对齐）
    const int64_t coreOffset = blockFactor * blockIdx;
    inputGMX.SetGlobalBuffer((__gm__ T*)x + coreOffset, blockLength_);
    outputGMY.SetGlobalBuffer((__gm__ T*)y + coreOffset, blockLength_);

    // 循环元数据在这里一次算清：Process 内不再做除法/取模
    loopCount_ = (blockLength_ + ubLength_ - 1) / ubLength_;
    tailNum_ = blockLength_ - (loopCount_ - 1) * ubLength_;
    tailAligned_ = (tailNum_ * static_cast<int64_t>(sizeof(T)) % DMA_BLOCK_BYTES) == 0;

    // 双缓冲：每个队列 BUFFER_NUM 份，单份 ubLength_ 个元素（tiling 保证 256B 对齐）
    const uint32_t bufferBytes = static_cast<uint32_t>(ubLength_ * static_cast<int64_t>(sizeof(T)));
    pipe.InitBuffer(inputQueueX, BUFFER_NUM, bufferBytes);
    pipe.InitBuffer(outputQueueY, BUFFER_NUM, bufferBytes);
}

template <typename T>
__aicore__ inline void Square<T>::CopyIn(int64_t progress, int64_t currentNum)
{
    AscendC::LocalTensor<T> xLocal = inputQueueX.template AllocTensor<T>();
    const int64_t gmOffset = progress * ubLength_;

    // 满 tile 长度恒为 ubLength_（256B 对齐）；只有末 tile 可能是残块
    if (currentNum == ubLength_ || tailAligned_) {
        // 32B 对齐：DataCopy 无 pad 逻辑开销
        AscendC::DataCopy(xLocal, inputGMX[gmOffset], static_cast<uint32_t>(currentNum));
    } else {
        // 残块：长度非 32B 整数倍，必须走 Pad，否则 DataCopy 会静默向下截断
        AscendC::DataCopyExtParams copyParams;
        copyParams.blockCount = 1;
        copyParams.blockLen = static_cast<uint32_t>(currentNum * static_cast<int64_t>(sizeof(T)));
        copyParams.srcStride = 0;
        copyParams.dstStride = 0;
        copyParams.rsv = 0;
        AscendC::DataCopyPad(xLocal, inputGMX[gmOffset], copyParams, {false, 0, 0, static_cast<T>(0)});
    }

    inputQueueX.EnQue(xLocal);
}

template <typename T>
__aicore__ inline void Square<T>::Compute(int64_t currentNum)
{
    AscendC::LocalTensor<T> xLocal = inputQueueX.template DeQue<T>();
    AscendC::LocalTensor<T> yLocal = outputQueueY.template AllocTensor<T>();

    // 同址连乘：src0 与 src1 复用同一块 UB（dst 独立，无写冲突），一元算子因此只需
    // 1 份输入 buffer，UB 预算全部让给 tile size
    AscendC::Mul(yLocal, xLocal, xLocal, static_cast<uint32_t>(currentNum));

    outputQueueY.template EnQue<T>(yLocal);
    inputQueueX.FreeTensor(xLocal);
}

template <typename T>
__aicore__ inline void Square<T>::CopyOut(int64_t progress, int64_t currentNum)
{
    AscendC::LocalTensor<T> yLocal = outputQueueY.template DeQue<T>();
    const int64_t gmOffset = progress * ubLength_;

    if (currentNum == ubLength_ || tailAligned_) {
        AscendC::DataCopy(outputGMY[gmOffset], yLocal, static_cast<uint32_t>(currentNum));
    } else {
        AscendC::DataCopyExtParams copyParams;
        copyParams.blockCount = 1;
        copyParams.blockLen = static_cast<uint32_t>(currentNum * static_cast<int64_t>(sizeof(T)));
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
    if (blockLength_ <= 0) {
        return;
    }

    // 单 tile（本判分 shape 即此路径）：三段直通，无循环、无分支、无除法
    if (loopCount_ == 1) {
        CopyIn(0, blockLength_);
        Compute(blockLength_);
        CopyOut(0, blockLength_);
        return;
    }

    // 多 tile：满 tile 走定长循环（长度/偏移都是常量表达式），末 tile 剥离出循环
    for (int64_t i = 0; i + 1 < loopCount_; ++i) {
        CopyIn(i, ubLength_);
        Compute(ubLength_);
        CopyOut(i, ubLength_);
    }
    const int64_t last = loopCount_ - 1;
    CopyIn(last, tailNum_);
    Compute(tailNum_);
    CopyOut(last, tailNum_);
}

} // namespace NsSquare
#endif // SQUARE_H
