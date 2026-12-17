/*!
 * \file silu.h
 * \brief Silu 算子 kernel 类定义
 *
 * 计算公式：y = x * sigmoid(x)
 * 复合计算（Sigmoid + Mul），输出 Tensor 复用为中间结果，无需额外临时 Tensor
 */

#ifndef SILU_H
#define SILU_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "silu_tiling_data.h"
#include "silu_tiling_key.h"

namespace NsSilu {

using namespace AscendC;

constexpr int32_t BUFFER_NUM = 1;  // 单块处理时无需双缓冲，减少队列与 UB 分配开销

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
    // 半精度输入时用 fp32 中间缓冲计算，避免 sigmoid 结果回落半精度带来的精度损失
    TBuf<TPosition::VECCALC> fp32BufX;
    TBuf<TPosition::VECCALC> fp32BufY;

    GlobalTensor<T> inputGMX;
    GlobalTensor<T> outputGMY;

    int64_t blockLength_ = 0;
    int64_t ubLength_ = 0;
};

template <typename T>
__aicore__ inline void Silu<T>::Init(GM_ADDR x, GM_ADDR y, const SiluTilingData* tilingData)
{
    this->blockLength_ = static_cast<int64_t>(tilingData->blockFactor);
    this->ubLength_ = static_cast<int64_t>(tilingData->ubFactor);
    if (this->blockLength_ <= 0) {
        this->blockLength_ = 0;
        this->ubLength_ = 0;
        return;
    }
    if (this->ubLength_ <= 0 || this->ubLength_ > this->blockLength_) {
        this->ubLength_ = this->blockLength_;
    }

    // 每个核承载的 GM 起始地址：按 blockFactor 多核切分
    uint64_t offset = static_cast<uint64_t>(this->blockLength_) * static_cast<uint64_t>(AscendC::GetBlockIdx());
    inputGMX.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x) + offset, this->blockLength_);
    outputGMY.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(y) + offset, this->blockLength_);

    if constexpr (sizeof(T) == 2) {
        pipe.InitBuffer(fp32BufX, static_cast<uint32_t>(this->ubLength_ * static_cast<int64_t>(sizeof(float))));
        pipe.InitBuffer(fp32BufY, static_cast<uint32_t>(this->ubLength_ * static_cast<int64_t>(sizeof(float))));
    }
    pipe.InitBuffer(inputQueueX, BUFFER_NUM, static_cast<uint32_t>(this->ubLength_ * static_cast<int64_t>(sizeof(T))));
    pipe.InitBuffer(outputQueueY, BUFFER_NUM, static_cast<uint32_t>(this->ubLength_ * static_cast<int64_t>(sizeof(T))));
}

template <typename T>
__aicore__ inline void Silu<T>::CopyIn(int64_t progress, int64_t currentNum)
{
    LocalTensor<T> xLocal = inputQueueX.AllocTensor<T>();
    DataCopy(xLocal, inputGMX[progress * this->ubLength_], static_cast<uint32_t>(currentNum));
    inputQueueX.EnQue(xLocal);
}

template <typename T>
__aicore__ inline void Silu<T>::Compute(int64_t currentNum)
{
    LocalTensor<T> xLocal = inputQueueX.DeQue<T>();
    LocalTensor<T> yLocal = outputQueueY.AllocTensor<T>();
    uint32_t calCount = static_cast<uint32_t>(currentNum);
    if constexpr (sizeof(T) == 2) {
        // fp16/bf16：转 fp32 计算 y = x * sigmoid(x)，再转回原 dtype
        LocalTensor<float> xFp32 = fp32BufX.Get<float>();
        LocalTensor<float> yFp32 = fp32BufY.Get<float>();
        Cast(xFp32, xLocal, RoundMode::CAST_NONE, calCount);
        Sigmoid(yFp32, xFp32, calCount);
        Mul(yFp32, xFp32, yFp32, calCount);
        Cast(yLocal, yFp32, RoundMode::CAST_RINT, calCount);
    } else {
        // fp32：输出 Tensor 复用为中间结果，先算 sigmoid(x) 再乘回 x
        Sigmoid(yLocal, xLocal, calCount);
        Mul(yLocal, xLocal, yLocal, calCount);
    }
    outputQueueY.EnQue<T>(yLocal);
    inputQueueX.FreeTensor(xLocal);
}

template <typename T>
__aicore__ inline void Silu<T>::CopyOut(int64_t progress, int64_t currentNum)
{
    LocalTensor<T> yLocal = outputQueueY.DeQue<T>();
    DataCopy(outputGMY[progress * this->ubLength_], yLocal, static_cast<uint32_t>(currentNum));
    outputQueueY.FreeTensor(yLocal);
}

template <typename T>
__aicore__ inline void Silu<T>::Process()
{
    if (this->blockLength_ <= 0 || this->ubLength_ <= 0) {
        return;
    }
    int64_t loopCount = this->blockLength_ / this->ubLength_;
    for (int64_t i = 0; i < loopCount; i++) {
        CopyIn(i, this->ubLength_);
        Compute(this->ubLength_);
        CopyOut(i, this->ubLength_);
    }
    int64_t tailNum = this->blockLength_ - loopCount * this->ubLength_;
    if (tailNum > 0) {
        CopyIn(loopCount, tailNum);
        Compute(tailNum);
        CopyOut(loopCount, tailNum);
    }
}

} // namespace NsSilu
#endif // SILU_H
