/*!
 * \file silu.h
 * \brief Silu 算子 kernel 类定义
 */

#ifndef SILU_H
#define SILU_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "silu_tiling_data.h"
#include "silu_tiling_key.h"

namespace NsSilu {

using namespace AscendC;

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
    TBuf<QuePosition::VECCALC> tmpBufX;   // half 模式: x 的 float 副本
    TBuf<QuePosition::VECCALC> tmpBufT1;  // 中间结果 t1（float 精度）
    TBuf<QuePosition::VECCALC> tmpBufT2;  // 中间结果 t2（float 精度）

    GlobalTensor<T> inputGMX;
    GlobalTensor<T> outputGMY;

    int64_t blockLength_ = 0;
    int64_t ubLength_ = 0;
};

// SiLU: y = x * sigmoid(x) = x / (1 + exp(-x))
template <typename T>
__aicore__ inline void Silu<T>::Init(GM_ADDR x, GM_ADDR y, const SiluTilingData* tilingData)
{
    // 多核切分：本核起始偏移与实际处理数量（尾核不足 blockFactor，越界核处理 0 个元素）
    int64_t start = AscendC::GetBlockIdx() * tilingData->blockFactor;
    blockLength_ = tilingData->totalNum - start;
    if (blockLength_ > tilingData->blockFactor) {
        blockLength_ = tilingData->blockFactor;
    }
    ubLength_ = tilingData->ubFactor;
    if (blockLength_ <= 0 || ubLength_ <= 0) {
        blockLength_ = 0;
        return;
    }

    // 设置每个核的 Global Memory 起始地址
    inputGMX.SetGlobalBuffer((__gm__ T*)x + start, blockLength_);
    outputGMY.SetGlobalBuffer((__gm__ T*)y + start, blockLength_);
    // 为队列分配 UB 内存（双缓冲）
    pipe.InitBuffer(inputQueueX, BUFFER_NUM, ubLength_ * sizeof(T));
    pipe.InitBuffer(outputQueueY, BUFFER_NUM, ubLength_ * sizeof(T));
    // 中间结果统一用 float 精度（golden 参考为 fp64 计算后转 dtype，half 中间量舍入会超容差）
    if constexpr (sizeof(T) == 4) {
        pipe.InitBuffer(tmpBufT1, ubLength_ * sizeof(float));
        pipe.InitBuffer(tmpBufT2, ubLength_ * sizeof(float));
    } else {
        pipe.InitBuffer(tmpBufX, ubLength_ * sizeof(float));
        pipe.InitBuffer(tmpBufT1, ubLength_ * sizeof(float));
        pipe.InitBuffer(tmpBufT2, ubLength_ * sizeof(float));
    }
}

template <typename T>
__aicore__ inline void Silu<T>::CopyIn(int64_t progress, int64_t currentNum)
{
    LocalTensor<T> xLocal = inputQueueX.AllocTensor<T>();
    DataCopy(xLocal, inputGMX[progress * ubLength_], currentNum);
    inputQueueX.EnQue(xLocal);
}

template <typename T>
__aicore__ inline void Silu<T>::Compute(int64_t currentNum)
{
    LocalTensor<T> xLocal = inputQueueX.DeQue<T>();
    LocalTensor<T> yLocal = outputQueueY.AllocTensor<T>();
    if constexpr (sizeof(T) == 4) {
        // float: t1 = 1 + exp(-x)，y = x / t1
        LocalTensor<float> t1 = tmpBufT1.Get<float>();
        LocalTensor<float> t2 = tmpBufT2.Get<float>();
        AscendC::Muls(t1, xLocal, -1.0f, currentNum);
        AscendC::Exp(t2, t1, currentNum);
        AscendC::Adds(t1, t2, 1.0f, currentNum);
        AscendC::Div(yLocal, xLocal, t1, currentNum);
    } else {
        // half: 先转 float 高精度计算，结果转回 half（与 fp64 参考的舍入对齐）
        LocalTensor<float> xF = tmpBufX.Get<float>();
        LocalTensor<float> t1 = tmpBufT1.Get<float>();
        LocalTensor<float> t2 = tmpBufT2.Get<float>();
        AscendC::Cast(xF, xLocal, RoundMode::CAST_NONE, currentNum);
        AscendC::Muls(t1, xF, -1.0f, currentNum);
        AscendC::Exp(t2, t1, currentNum);
        AscendC::Adds(t1, t2, 1.0f, currentNum);
        AscendC::Div(t2, xF, t1, currentNum);
        AscendC::Cast(yLocal, t2, RoundMode::CAST_RINT, currentNum);
    }
    outputQueueY.EnQue<T>(yLocal);
    inputQueueX.FreeTensor(xLocal);
}

template <typename T>
__aicore__ inline void Silu<T>::CopyOut(int64_t progress, int64_t currentNum)
{
    LocalTensor<T> yLocal = outputQueueY.DeQue<T>();
    DataCopy(outputGMY[progress * ubLength_], yLocal, currentNum);
    outputQueueY.FreeTensor(yLocal);
}

template <typename T>
__aicore__ inline void Silu<T>::Process()
{
    if (blockLength_ <= 0 || ubLength_ <= 0) {
        return;
    }
    int64_t loopCount = (blockLength_ + ubLength_ - 1) / ubLength_;
    for (int64_t i = 0; i < loopCount; i++) {
        int64_t currentNum = (i == loopCount - 1) ? blockLength_ - i * ubLength_ : ubLength_;
        CopyIn(i, currentNum);
        Compute(currentNum);
        CopyOut(i, currentNum);
    }
}

} // namespace NsSilu
#endif // SILU_H
