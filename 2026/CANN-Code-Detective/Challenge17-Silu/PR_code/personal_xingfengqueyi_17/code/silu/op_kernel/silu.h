/*!
 * \file silu.h
 * \brief Silu 算子 kernel 类定义
 *
 * y = x * sigmoid(x)
 *
 * 计算通路（复用挑战 07 的 Sigmoid 指令）：
 *   Sigmoid(yLocal, xLocal, count)   // 中间结果直接写入 VECOUT 的输出 buffer
 *   Mul(yLocal, yLocal, xLocal, count)  // y = sigmoid(x) * x，输出 Tensor 原地复用
 * 全程不需要额外的 TBuf/VECCALC 临时 Tensor，UB 只保留输入、输出两条队列。
 */

#ifndef SILU_H
#define SILU_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "silu_tiling_data.h"
#include "silu_tiling_key.h"

namespace NsSilu {

using namespace AscendC;

constexpr int32_t BUFFER_NUM = 2;      // 每队列 buffer 块数（双缓冲）
constexpr int64_t UB_BLOCK_BYTES = 32; // UB 数据块大小，与 DataCopyPad 的 32B 对齐粒度一致

template <typename T>
class Silu {
public:
    __aicore__ inline Silu(){};

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, const SiluTilingData* tilingData);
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

    int64_t blockLength_ = 0;  // 本核负责的元素总数
    int64_t ubLength_ = 0;     // 单次 UB 循环处理的元素数
};

template <typename T>
__aicore__ inline void Silu<T>::Init(GM_ADDR x, GM_ADDR y, const SiluTilingData* tilingData)
{
    // 多核切分：GM 起始地址按 blockFactor * blockIdx 偏移，尾核按剩余元素数收敛
    const int64_t blockOffset = tilingData->blockFactor * static_cast<int64_t>(GetBlockIdx());
    const int64_t remaining = tilingData->totalNum - blockOffset;
    blockLength_ = remaining > 0 ? (remaining < tilingData->blockFactor ? remaining : tilingData->blockFactor) : 0;

    ubLength_ = tilingData->ubFactor;
    if (ubLength_ <= 0) {
        ubLength_ = 1;
    }
    // ubLength_ 同时是本核 GM 块步长，必须向上对齐到 32B 元素数，
    // 否则第 2 块起的 GM 起始地址不再 32B 对齐，DataCopyPad 会读到错位数据。
    const int64_t alignElem = UB_BLOCK_BYTES / static_cast<int64_t>(sizeof(T));
    ubLength_ = (ubLength_ + alignElem - 1) / alignElem * alignElem;

    inputGMX.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x) + blockOffset, blockLength_);
    outputGMY.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(y) + blockOffset, blockLength_);

    // 输入/输出两条队列，各 BUFFER_NUM 份，构成 Double Buffer。
    // buffer 字节数同样向上对齐到 32B，避免尾核 ubLength_ 收敛后出现非对齐 buffer 长度。
    const uint32_t bufBytes =
        static_cast<uint32_t>((ubLength_ * static_cast<int64_t>(sizeof(T)) + UB_BLOCK_BYTES - 1) /
                             UB_BLOCK_BYTES * UB_BLOCK_BYTES);
    pipe.InitBuffer(inputQueueX, BUFFER_NUM, bufBytes);
    pipe.InitBuffer(outputQueueY, BUFFER_NUM, bufBytes);
}

template <typename T>
__aicore__ inline void Silu<T>::CopyIn(int64_t progress, int64_t currentNum)
{
    LocalTensor<T> xLocal = inputQueueX.AllocTensor<T>();
    // 尾块元素数可能不是 32B 对齐，统一用 DataCopyPad 处理，保证尾部不丢数
    DataCopyExtParams copyParams{1, static_cast<uint32_t>(currentNum * sizeof(T)), 0, 0, 0};
    DataCopyPadExtParams<T> padParams{false, 0, 0, 0};
    DataCopyPad(xLocal, inputGMX[progress * ubLength_], copyParams, padParams);
    inputQueueX.EnQue(xLocal);
}

template <typename T>
__aicore__ inline void Silu<T>::Compute(int64_t currentNum)
{
    LocalTensor<T> xLocal = inputQueueX.DeQue<T>();
    LocalTensor<T> yLocal = outputQueueY.AllocTensor<T>();

    // 输出 Tensor 复用为中间结果：先算 sigmoid，再原地乘 x
    // 显式指定 isReuseSource=false，保证 xLocal 在 Sigmoid 后仍是原始 x，供 Mul 复用
    AscendC::Sigmoid<T, false>(yLocal, xLocal, static_cast<uint32_t>(currentNum));
    AscendC::Mul(yLocal, yLocal, xLocal, static_cast<uint32_t>(currentNum));

    inputQueueX.FreeTensor(xLocal);
    outputQueueY.EnQue(yLocal);
}

template <typename T>
__aicore__ inline void Silu<T>::CopyOut(int64_t progress, int64_t currentNum)
{
    LocalTensor<T> yLocal = outputQueueY.DeQue<T>();
    DataCopyExtParams copyParams{1, static_cast<uint32_t>(currentNum * sizeof(T)), 0, 0, 0};
    DataCopyPad(outputGMY[progress * ubLength_], yLocal, copyParams);
    outputQueueY.FreeTensor(yLocal);
}

template <typename T>
__aicore__ inline void Silu<T>::Process()
{
    if (blockLength_ <= 0) {
        return;
    }
    const int64_t loopCount = (blockLength_ + ubLength_ - 1) / ubLength_;
    for (int64_t progress = 0; progress < loopCount; ++progress) {
        const int64_t remaining = blockLength_ - progress * ubLength_;
        const int64_t currentNum = remaining < ubLength_ ? remaining : ubLength_;
        CopyIn(progress, currentNum);
        Compute(currentNum);
        CopyOut(progress, currentNum);
    }
}

} // namespace NsSilu
#endif // SILU_H
