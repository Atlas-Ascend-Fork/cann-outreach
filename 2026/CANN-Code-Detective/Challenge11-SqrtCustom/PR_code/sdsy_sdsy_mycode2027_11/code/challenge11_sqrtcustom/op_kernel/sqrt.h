/*!
 * \file sqrt.h
 * \brief Sqrt 算子 kernel 类定义
 *
 * 计算公式：y[i] = sqrt(x[i])
 * 三段式流水：CopyIn（GM -> UB）-> Compute（向量指令）-> CopyOut（UB -> GM）
 *
 * 精度与性能要点：
 *   1. fp32 直接在输出队列缓冲上计算，不额外申请 VECCALC 临时 Tensor。
 *   2. fp16/bf16 先升到 fp32 再算，最后用 CAST_RINT 一次性转回：
 *      16 位原生向量指令精度不足，升精度可把误差压到 1e-7 量级。
 *   3. 保留双缓冲队列，使多 tile 场景下搬运与计算重叠。
 */

#ifndef SQRT_H
#define SQRT_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "sqrt_tiling_data.h"
#include "sqrt_tiling_key.h"

#include <type_traits>

namespace NsSqrt {

using namespace AscendC;

constexpr int32_t BUFFER_NUM = 2;
// DataCopy 要求的 UB 块对齐字节数
constexpr int64_t UB_BLOCK_BYTES = 32;

// 向量指令包装：类名与向量指令同名（Sqrt），在类作用域内 `Sqrt(...)` 会被解析成
// 注入类名（构造函数），因此在命名空间作用域提前封装一层，保证调用到 AscendC 的指令。
template <typename T>
__aicore__ inline void VecOp(const LocalTensor<T>& dstLocal, const LocalTensor<T>& srcLocal, int32_t calCount)
{
    Sqrt(dstLocal, srcLocal, calCount);
}

template <typename T>
class Sqrt {
public:
    __aicore__ inline Sqrt(){};

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, const SqrtTilingData* tilingData);
    __aicore__ inline void Process();

private:
    __aicore__ inline void CopyIn(int64_t progress, int64_t currentNum);
    __aicore__ inline void CopyOut(int64_t progress, int64_t currentNum);
    __aicore__ inline void Compute(int64_t currentNum);
    __aicore__ inline void CopyInTile(const LocalTensor<T>& dstLocal, int64_t offset, int64_t currentNum);
    __aicore__ inline void CopyOutTile(const LocalTensor<T>& srcLocal, int64_t offset, int64_t currentNum);

private:
    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueueX;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outputQueueY;

    // 16 位类型的升精度临时缓冲（fp32 实例不申请，节省 UB）
    TBuf<TPosition::VECCALC> tmpBuf1_;
    TBuf<TPosition::VECCALC> tmpBuf2_;

    GlobalTensor<T> inputGMX;
    GlobalTensor<T> outputGMY;

    int64_t blockLength_ = 0;  // 本核实际处理的元素数（尾核可能小于 blockFactor）
    int64_t ubLength_ = 0;     // 单次 UB 循环处理的元素数
};

template <typename T>
__aicore__ inline void Sqrt<T>::Init(GM_ADDR x, GM_ADDR y, const SqrtTilingData* tilingData)
{
    int64_t gmOffset = tilingData->blockFactor * static_cast<int64_t>(GetBlockIdx());
    int64_t leftNum = tilingData->totalNum - gmOffset;
    if (leftNum < 0) {
        leftNum = 0;
    }
    blockLength_ = tilingData->blockFactor;
    blockLength_ = (leftNum < blockLength_) ? leftNum : blockLength_;
    ubLength_ = tilingData->ubFactor;

    uint32_t gmBufferSize = static_cast<uint32_t>((blockLength_ > 0) ? blockLength_ : 1);
    inputGMX.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x) + gmOffset, gmBufferSize);
    outputGMY.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(y) + gmOffset, gmBufferSize);

    // 空 Tensor 或非法 tiling：本核无任务，不申请 UB
    if (blockLength_ <= 0 || ubLength_ <= 0) {
        return;
    }

    uint32_t tileByteSize = static_cast<uint32_t>(ubLength_ * static_cast<int64_t>(sizeof(T)));
    pipe.InitBuffer(inputQueueX, BUFFER_NUM, tileByteSize);
    pipe.InitBuffer(outputQueueY, BUFFER_NUM, tileByteSize);
    if constexpr (!std::is_same<T, float>::value) {
        pipe.InitBuffer(tmpBuf1_, static_cast<uint32_t>(ubLength_ * static_cast<int64_t>(sizeof(float))));
    }
}

template <typename T>
__aicore__ inline void Sqrt<T>::CopyInTile(const LocalTensor<T>& dstLocal, int64_t offset, int64_t currentNum)
{
    if ((currentNum * static_cast<int64_t>(sizeof(T))) % UB_BLOCK_BYTES == 0) {
        DataCopy(dstLocal, inputGMX[offset], static_cast<int32_t>(currentNum));
    } else {
        // 尾块不满足 32B 对齐：用 DataCopyPad 避免越界
        DataCopyExtParams copyParams{1, static_cast<uint32_t>(currentNum * sizeof(T)), 0, 0, 0};
        DataCopyPadExtParams<T> padParams{false, 0, 0, 0};
        DataCopyPad(dstLocal, inputGMX[offset], copyParams, padParams);
    }
}

template <typename T>
__aicore__ inline void Sqrt<T>::CopyOutTile(const LocalTensor<T>& srcLocal, int64_t offset, int64_t currentNum)
{
    if ((currentNum * static_cast<int64_t>(sizeof(T))) % UB_BLOCK_BYTES == 0) {
        DataCopy(outputGMY[offset], srcLocal, static_cast<int32_t>(currentNum));
    } else {
        DataCopyExtParams copyParams{1, static_cast<uint32_t>(currentNum * sizeof(T)), 0, 0, 0};
        DataCopyPad(outputGMY[offset], srcLocal, copyParams);
    }
}

template <typename T>
__aicore__ inline void Sqrt<T>::CopyIn(int64_t progress, int64_t currentNum)
{
    LocalTensor<T> xLocal = inputQueueX.AllocTensor<T>();
    CopyInTile(xLocal, progress * ubLength_, currentNum);
    inputQueueX.EnQue(xLocal);
}

template <typename T>
__aicore__ inline void Sqrt<T>::Compute(int64_t currentNum)
{
    LocalTensor<T> xLocal = inputQueueX.DeQue<T>();
    LocalTensor<T> yLocal = outputQueueY.AllocTensor<T>();
    int32_t calCount = static_cast<int32_t>(currentNum);

    if constexpr (std::is_same<T, float>::value) {
        VecOp<T>(yLocal, xLocal, calCount);
    } else {
        // fp16 / bf16：升 fp32 计算再一次性转回，保证精度
        LocalTensor<float> tmp1 = tmpBuf1_.Get<float>();
        Cast(tmp1, xLocal, RoundMode::CAST_NONE, calCount);
        VecOp<float>(tmp1, tmp1, calCount);
        Cast(yLocal, tmp1, RoundMode::CAST_RINT, calCount);
    }

    outputQueueY.EnQue(yLocal);
    inputQueueX.FreeTensor(xLocal);
}

template <typename T>
__aicore__ inline void Sqrt<T>::CopyOut(int64_t progress, int64_t currentNum)
{
    LocalTensor<T> yLocal = outputQueueY.DeQue<T>();
    CopyOutTile(yLocal, progress * ubLength_, currentNum);
    outputQueueY.FreeTensor(yLocal);
}

template <typename T>
__aicore__ inline void Sqrt<T>::Process()
{
    if (blockLength_ <= 0 || ubLength_ <= 0) {
        return;
    }
    // 本核负责 blockLength_ 个元素，按 ubLength_ 分块循环
    int64_t loopCount = (blockLength_ + ubLength_ - 1) / ubLength_;
    for (int64_t i = 0; i < loopCount; i++) {
        int64_t currentNum = blockLength_ - i * ubLength_;
        if (currentNum > ubLength_) {
            currentNum = ubLength_;
        }
        CopyIn(i, currentNum);
        Compute(currentNum);
        CopyOut(i, currentNum);
    }
}

} // namespace NsSqrt
#endif // SQRT_H
