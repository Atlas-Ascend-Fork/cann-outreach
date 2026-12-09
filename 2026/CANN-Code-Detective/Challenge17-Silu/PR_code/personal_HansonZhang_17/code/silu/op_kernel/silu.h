/*!
 * \file silu.h
 * \brief Silu 算子 kernel 类定义
 *
 * 第 17 期（Challenge17-Silu）：单输入、无属性
 *
 *     y[i] = x[i] * sigmoid(x[i])      （Swish / SiLU）
 *
 * ★ 官方 desc 的实现提示（逐字）：
 *   「kernel 内复用挑战 07 的 `Sigmoid` 指令再接一次 `Mul` 即可，
 *     亮点在于输出 Tensor 直接复用为中间结果，全程无需临时 Tensor」
 *   ⇒ Compute() 的写法：
 *        Sigmoid(yLocal, xLocal, count);            // 中间结果写进输出 buffer
 *        Mul(yLocal, xLocal, yLocal, count);        // y = x * sigmoid(x)，原地复用
 *   ⇒ **不要**申请 TBuf 临时 Tensor，也不要逐元素标量循环（性能虽不影响判定，
 *     但官方明确点出了「复用输出 Tensor」这个实现要点）。
 *
 * ★ 对齐说明：
 *   host 侧把 blockFactor / ubFactor 都按 32 字节 DMA 粒度取整；
 *   但末尾核的 blockLength_ = totalNum - offset 是**截断值**，
 *   当 totalNum 不是 32 字节对齐单位的整数倍时该截断值不再对齐 ⇒
 *   这种尾块走 DataCopyPad（见 CopyIn / CopyOut）；UB 容量一律按对齐后的 ubFactor 申请。
 */

#ifndef SILU_H
#define SILU_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "silu_tiling_data.h"
#include "silu_tiling_key.h"

namespace NsSilu {

using namespace AscendC;

// 队列 buffer 块数：2 ⇒ Double Buffer（官方 desc 的「性能优化」条目）
constexpr int32_t BUFFER_NUM = 2;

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

    int64_t blockLength_ = 0; // 本核负责的元素总数
    int64_t ubLength_ = 0;    // 单个 tile 的元素个数
    int64_t tileNum_ = 0;     // 本核需要的 tile 数量
};

template <typename T>
__aicore__ inline void Silu<T>::Init(GM_ADDR x, GM_ADDR y, const SiluTilingData* tilingData)
{
    const int64_t totalNum = tilingData->totalNum;
    const int64_t blockOffset = static_cast<int64_t>(GetBlockIdx()) * tilingData->blockFactor;

    blockLength_ = tilingData->blockFactor;
    if (blockOffset + blockLength_ > totalNum) {
        blockLength_ = totalNum - blockOffset;
    }
    if (blockLength_ <= 0) {
        blockLength_ = 0;
        ubLength_ = 0;
        tileNum_ = 0;
        return;
    }

    ubLength_ = tilingData->ubFactor;
    if (ubLength_ > blockLength_) {
        ubLength_ = blockLength_;
    }
    if (ubLength_ <= 0) {
        tileNum_ = 0;
        return;
    }
    tileNum_ = (blockLength_ + ubLength_ - 1) / ubLength_;

    inputGMX.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x) + blockOffset, blockLength_);
    outputGMY.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(y) + blockOffset, blockLength_);

    // ★ UB 申请量必须与 host 侧 tiling 的 ubFactor 预算口径严格一致：
    //   bytesPerElement = 2 队列 × BUFFER_NUM × sizeof(T)
    const int64_t bufferElems = tilingData->ubFactor > 0 ? tilingData->ubFactor : 1;
    pipe.InitBuffer(inputQueueX, BUFFER_NUM, static_cast<uint32_t>(bufferElems * sizeof(T)));
    pipe.InitBuffer(outputQueueY, BUFFER_NUM, static_cast<uint32_t>(bufferElems * sizeof(T)));
}

template <typename T>
__aicore__ inline void Silu<T>::Process()
{
    if (blockLength_ <= 0 || tileNum_ <= 0) {
        return;
    }
    for (int64_t i = 0; i < tileNum_; i++) {
        int64_t currentNum = blockLength_ - i * ubLength_;
        if (currentNum > ubLength_) {
            currentNum = ubLength_;
        }
        if (currentNum <= 0) {
            break;
        }
        CopyIn(i, currentNum);
        Compute(currentNum);
        CopyOut(i, currentNum);
    }
}

template <typename T>
__aicore__ inline void Silu<T>::CopyIn(int64_t progress, int64_t currentNum)
{
    LocalTensor<T> xLocal = inputQueueX.AllocTensor<T>();
    const int64_t offset = progress * ubLength_;

    constexpr int64_t alignNum = 32 / sizeof(T);
    if (currentNum % alignNum == 0) {
        DataCopy(xLocal, inputGMX[offset], static_cast<uint32_t>(currentNum));
    } else {
        const DataCopyExtParams copyParams{
            1, static_cast<uint32_t>(currentNum * sizeof(T)), 0, 0, 0};
        const uint8_t padElems = static_cast<uint8_t>(alignNum - currentNum % alignNum);
        const DataCopyPadExtParams<T> padParams{
            true, 0, padElems, static_cast<T>(0)};
        DataCopyPad(xLocal, inputGMX[offset], copyParams, padParams);
    }
    inputQueueX.EnQue(xLocal);
}

template <typename T>
__aicore__ inline void Silu<T>::Compute(int64_t currentNum)
{
    LocalTensor<T> xLocal = inputQueueX.DeQue<T>();
    LocalTensor<T> yLocal = outputQueueY.AllocTensor<T>();
    const uint32_t count = static_cast<uint32_t>(currentNum);

    // ★ 官方 desc 的实现要点：输出 Tensor 直接复用为 sigmoid 的中间结果
    //   Sigmoid(dst, src, count)  → yLocal = sigmoid(xLocal)
    //   Mul(dst, src0, src1, count) → yLocal = xLocal * yLocal
    //   两个指令均为 Ascend C 原生 Vector API（本仓已合入代码可交叉见证：
    //   Challenge07 的 sigmoid.h 用 AscendC::Sigmoid(dst, src, count)，
    //   op_02_mul 的多份实现用 AscendC::Mul(dst, src0, src1, count)）。
    //   ⚠️ 需要用平台官方模板 + 只读 UT 再核对一次签名（A 级证据）。
    AscendC::Sigmoid(yLocal, xLocal, count);
    AscendC::Mul(yLocal, xLocal, yLocal, count);

    outputQueueY.EnQue(yLocal);
    inputQueueX.FreeTensor(xLocal);
}

template <typename T>
__aicore__ inline void Silu<T>::CopyOut(int64_t progress, int64_t currentNum)
{
    LocalTensor<T> yLocal = outputQueueY.DeQue<T>();
    const int64_t offset = progress * ubLength_;

    constexpr int64_t alignNum = 32 / sizeof(T);
    if (currentNum % alignNum == 0) {
        DataCopy(outputGMY[offset], yLocal, static_cast<uint32_t>(currentNum));
    } else {
        const DataCopyExtParams copyParams{
            1, static_cast<uint32_t>(currentNum * sizeof(T)), 0, 0, 0};
        DataCopyPad(outputGMY[offset], yLocal, copyParams);
    }
    outputQueueY.FreeTensor(yLocal);
}

} // namespace NsSilu
#endif // SILU_H
