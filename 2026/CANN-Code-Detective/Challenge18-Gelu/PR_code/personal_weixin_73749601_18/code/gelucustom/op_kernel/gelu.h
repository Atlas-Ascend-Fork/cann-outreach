/*!
 * \file gelu.h
 * \brief Gelu 算子 kernel 类定义
 */

#ifndef GELU_H
#define GELU_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "gelu_tiling_data.h"
#include "gelu_tiling_key.h"

namespace NsGelu {

using namespace AscendC;

constexpr int32_t BUFFER_NUM = 2;

template <typename T>
class Gelu {
public:
    __aicore__ inline Gelu(){};

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, const GeluTilingData* tilingData);
    __aicore__ inline void Process();

private:
    __aicore__ inline void CopyIn(int64_t progress, int64_t currentNum);
    __aicore__ inline void CopyOut(int64_t progress, int64_t currentNum);
    __aicore__ inline void Compute(int64_t currentNum);

private:
    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueueX;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outputQueueY;
    TBuf<TPosition::VECCALC> tmpBuf;  // 临时：多项式/中间结果链（单块复用）

    GlobalTensor<T> inputGMX;
    GlobalTensor<T> outputGMY;

    int64_t blockLength_ = 0;
    int64_t ubLength_ = 0;
};

template <typename T>
__aicore__ inline void Gelu<T>::Init(GM_ADDR x, GM_ADDR y, const GeluTilingData* tilingData)
{
    // 本核处理的 GM 起始偏移 = 核号 × 每核元素数
    int64_t start = static_cast<int64_t>(GetBlockIdx()) * tilingData->blockFactor;
    // 最后一核可能不足 blockFactor，取剩余元素数，防止越界读写
    blockLength_ = tilingData->blockFactor;
    if (start + blockLength_ > tilingData->totalNum) {
        blockLength_ = tilingData->totalNum - start;
    }
    ubLength_ = tilingData->ubFactor;

    inputGMX.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x) + start, blockLength_);
    outputGMY.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(y) + start, blockLength_);

    // 为输入/输出队列分配 UB 内存（Double Buffer，共 BUFFER_NUM 块），
    // 并为全链路复合计算的中间多项式链分配一块临时 Tensor
    pipe.InitBuffer(inputQueueX, BUFFER_NUM, ubLength_ * sizeof(T));
    pipe.InitBuffer(outputQueueY, BUFFER_NUM, ubLength_ * sizeof(T));
    pipe.InitBuffer(tmpBuf, ubLength_ * sizeof(T));
}

template <typename T>
__aicore__ inline void Gelu<T>::CopyIn(int64_t progress, int64_t currentNum)
{
    // 分配 UB 空间 → 从 GM 搬入当前 tile → 入队
    LocalTensor<T> xLocal = inputQueueX.AllocTensor<T>();
    DataCopy(xLocal, inputGMX[progress * ubLength_], currentNum);
    inputQueueX.EnQue(xLocal);
}

template <typename T>
__aicore__ inline void Gelu<T>::Compute(int64_t currentNum)
{
    // 输入出队 → 逐元素 Gelu（tanh 近似）→ 结果入队 → 释放输入
    // y = 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
    // 全链路复合：Mul(x³) → Muls(a) → Add(x) → Muls(c) → Tanh → Adds(1) → Mul(x) → Muls(0.5)
    // 中间多项式链在一块 TBuf<VECCALC> 上复用，常量经 static_cast<T> 适配模板类型
    LocalTensor<T> xLocal = inputQueueX.DeQue<T>();
    LocalTensor<T> yLocal = outputQueueY.AllocTensor<T>();
    LocalTensor<T> tmpLocal = tmpBuf.Get<T>();
    AscendC::Mul(tmpLocal, xLocal, xLocal, currentNum);                  // t = x * x
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Mul(tmpLocal, tmpLocal, xLocal, currentNum);                // t = x^3
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Muls(tmpLocal, tmpLocal, static_cast<T>(0.044715), currentNum);   // t = a * x^3
    AscendC::Add(tmpLocal, tmpLocal, xLocal, currentNum);                // t = x + a * x^3
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Muls(tmpLocal, tmpLocal, static_cast<T>(0.7978845608), currentNum); // t = c * (x + a * x^3)
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Tanh(tmpLocal, tmpLocal, currentNum);                       // t = tanh(...)
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Adds(tmpLocal, tmpLocal, static_cast<T>(1.0), currentNum);  // t = 1 + tanh(...)
    AscendC::Mul(tmpLocal, tmpLocal, xLocal, currentNum);                // t = x * (1 + tanh(...))
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Muls(yLocal, tmpLocal, static_cast<T>(0.5), currentNum);    // y = 0.5 * x * (1 + tanh(...))
    outputQueueY.EnQue(yLocal);
    inputQueueX.FreeTensor(xLocal);
}

template <typename T>
__aicore__ inline void Gelu<T>::CopyOut(int64_t progress, int64_t currentNum)
{
    // 结果出队 → 搬回 GM → 释放 UB 空间
    LocalTensor<T> yLocal = outputQueueY.DeQue<T>();
    DataCopy(outputGMY[progress * ubLength_], yLocal, currentNum);
    outputQueueY.FreeTensor(yLocal);
}

template <typename T>
__aicore__ inline void Gelu<T>::Process()
{
    // 按 ubLength_ 将本核数据切成若干 tile，流水线执行 CopyIn → Compute → CopyOut
    int64_t loopCount = (blockLength_ + ubLength_ - 1) / ubLength_;
    for (int64_t i = 0; i < loopCount; i++) {
        int64_t currentNum = ubLength_;
        if ((i + 1) * ubLength_ > blockLength_) {
            currentNum = blockLength_ - i * ubLength_;  // 最后一个 tile 取剩余量
        }
        CopyIn(i, currentNum);
        Compute(currentNum);
        CopyOut(i, currentNum);
    }
}

} // namespace NsGelu
#endif // GELU_H
