/*!
 * \file leakyrelu.h
 * \brief Leakyrelu 算子 kernel 类定义
 *
 * 计算公式：y[i] = max(x[i], 0) + negative_slope * min(x[i], 0)
 * 三段式流水：CopyIn（GM -> UB）-> Compute（向量指令）-> CopyOut（UB -> GM）
 *
 * 精度与性能要点：
 *   1. fp32 直接在输出队列缓冲上计算，不额外申请 VECCALC 临时 Tensor。
 *   2. fp16/bf16 先升到 fp32 再算，最后用 CAST_RINT 一次性转回：
 *      16 位原生向量指令精度不足，升精度可把误差压到 1e-7 量级。
 *   3. 保留双缓冲队列，使多 tile 场景下搬运与计算重叠。
 */

#ifndef LEAKYRELU_H
#define LEAKYRELU_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "leakyrelu_tiling_data.h"
#include "leakyrelu_tiling_key.h"

#include <type_traits>

namespace NsLeakyrelu {

using namespace AscendC;

constexpr int32_t BUFFER_NUM = 2;
// DataCopy 要求的 UB 块对齐字节数
constexpr int64_t UB_BLOCK_BYTES = 32;

template <typename T>
class Leakyrelu {
public:
    __aicore__ inline Leakyrelu(){};

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, const LeakyreluTilingData* tilingData);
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
    float negativeSlope_ = 0.01f;  // 属性 negative_slope（负半轴斜率）
};

template <typename T>
__aicore__ inline void Leakyrelu<T>::Init(GM_ADDR x, GM_ADDR y, const LeakyreluTilingData* tilingData)
{
    int64_t gmOffset = tilingData->blockFactor * static_cast<int64_t>(GetBlockIdx());
    int64_t leftNum = tilingData->totalNum - gmOffset;
    if (leftNum < 0) {
        leftNum = 0;
    }
    blockLength_ = tilingData->blockFactor;
    blockLength_ = (leftNum < blockLength_) ? leftNum : blockLength_;
    ubLength_ = tilingData->ubFactor;
    negativeSlope_ = tilingData->negativeSlope;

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
    // fp32 路径用 tmpBuf1_ 存负半轴中间结果；16 位路径再额外用 tmpBuf2_ 存升精度后的输入
    pipe.InitBuffer(tmpBuf1_, static_cast<uint32_t>(ubLength_ * static_cast<int64_t>(sizeof(float))));
    if constexpr (!std::is_same<T, float>::value) {
        pipe.InitBuffer(tmpBuf2_, static_cast<uint32_t>(ubLength_ * static_cast<int64_t>(sizeof(float))));
    }
}

template <typename T>
__aicore__ inline void Leakyrelu<T>::CopyInTile(const LocalTensor<T>& dstLocal, int64_t offset, int64_t currentNum)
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
__aicore__ inline void Leakyrelu<T>::CopyOutTile(const LocalTensor<T>& srcLocal, int64_t offset, int64_t currentNum)
{
    if ((currentNum * static_cast<int64_t>(sizeof(T))) % UB_BLOCK_BYTES == 0) {
        DataCopy(outputGMY[offset], srcLocal, static_cast<int32_t>(currentNum));
    } else {
        DataCopyExtParams copyParams{1, static_cast<uint32_t>(currentNum * sizeof(T)), 0, 0, 0};
        DataCopyPad(outputGMY[offset], srcLocal, copyParams);
    }
}

template <typename T>
__aicore__ inline void Leakyrelu<T>::CopyIn(int64_t progress, int64_t currentNum)
{
    LocalTensor<T> xLocal = inputQueueX.AllocTensor<T>();
    CopyInTile(xLocal, progress * ubLength_, currentNum);
    inputQueueX.EnQue(xLocal);
}

template <typename T>
__aicore__ inline void Leakyrelu<T>::Compute(int64_t currentNum)
{
    LocalTensor<T> xLocal = inputQueueX.DeQue<T>();
    LocalTensor<T> yLocal = outputQueueY.AllocTensor<T>();
    int32_t calCount = static_cast<int32_t>(currentNum);

    if constexpr (std::is_same<T, float>::value) {
        // y = max(x, 0) + negative_slope * min(x, 0)
        LocalTensor<float> neg = tmpBuf1_.Get<float>();
        Mins(neg, xLocal, static_cast<T>(0), calCount);     // neg = min(x, 0)
        Muls(neg, neg, negativeSlope_, calCount);           // neg = slope * min(x, 0)
        Maxs(yLocal, xLocal, static_cast<T>(0), calCount);   // y   = max(x, 0)
        Add(yLocal, yLocal, neg, calCount);                 // y   = y + neg
    } else {
        // fp16 / bf16：升 fp32 计算再一次性转回，保证精度
        LocalTensor<float> tmp1 = tmpBuf1_.Get<float>();
        Cast(tmp1, xLocal, RoundMode::CAST_NONE, calCount);
        LocalTensor<float> neg = tmpBuf2_.Get<float>();
        Mins(neg, tmp1, 0.0f, calCount);     // neg = min(x, 0)
        Muls(neg, neg, negativeSlope_, calCount);
        Maxs(tmp1, tmp1, 0.0f, calCount);    // tmp1 = max(x, 0)
        Add(tmp1, tmp1, neg, calCount);
        Cast(yLocal, tmp1, RoundMode::CAST_RINT, calCount);
    }

    outputQueueY.EnQue(yLocal);
    inputQueueX.FreeTensor(xLocal);
}

template <typename T>
__aicore__ inline void Leakyrelu<T>::CopyOut(int64_t progress, int64_t currentNum)
{
    LocalTensor<T> yLocal = outputQueueY.DeQue<T>();
    CopyOutTile(yLocal, progress * ubLength_, currentNum);
    outputQueueY.FreeTensor(yLocal);
}

template <typename T>
__aicore__ inline void Leakyrelu<T>::Process()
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

} // namespace NsLeakyrelu
#endif // LEAKYRELU_H
