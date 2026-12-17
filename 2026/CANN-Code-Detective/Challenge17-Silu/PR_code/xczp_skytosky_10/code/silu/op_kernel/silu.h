/*!
 * \file silu.h
 * \brief Silu 算子 kernel 类定义
 *
 * silu(x) = x * sigmoid(x) = x / (1 + exp(-x))
 *
 * 所有 dtype 统一升 fp32 计算，再按 dtype 回写；fp32 输入直接计算。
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
constexpr int64_t PAD_ELEMS = 64;  // 向量 API 32B 块读的越界余量

__aicore__ inline int64_t SiluMin(int64_t a, int64_t b)
{
    return a < b ? a : b;
}

__aicore__ inline int64_t SiluMax(int64_t a, int64_t b)
{
    return a > b ? a : b;
}

template <typename T>
class Silu {
public:
    __aicore__ inline Silu(){};

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, const SiluTilingData* tilingData);
    __aicore__ inline void Process();

private:
    __aicore__ inline void CopyIn(int64_t offset, int64_t currentNum);
    __aicore__ inline void CopyOut(int64_t offset, int64_t currentNum);
    __aicore__ inline void Compute(int64_t currentNum);

private:
    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueueX;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outputQueueY;
    TBuf<TPosition::VECCALC> fp32X;
    TBuf<TPosition::VECCALC> fp32D;
    TBuf<TPosition::VECCALC> fp32Y;

    GlobalTensor<T> inputGMX;
    GlobalTensor<T> outputGMY;

    int64_t blockFactor_ = 0;
    int64_t blockLength_ = 0;
    int64_t ubLength_ = 0;
};

template <typename T>
__aicore__ inline void Silu<T>::Init(GM_ADDR x, GM_ADDR y, const SiluTilingData* tilingData)
{
    blockFactor_ = tilingData->blockFactor;
    ubLength_ = tilingData->ubFactor;

    const int64_t totalNum = tilingData->totalNum;
    const int64_t base = static_cast<int64_t>(GetBlockIdx()) * blockFactor_;
    blockLength_ = SiluMin(blockFactor_, SiluMax(totalNum - base, 0));

    if (totalNum <= 0 || ubLength_ <= 0 || blockLength_ <= 0) {
        blockLength_ = 0;
        return;
    }

    inputGMX.SetGlobalBuffer((__gm__ T*)x, totalNum);
    outputGMY.SetGlobalBuffer((__gm__ T*)y, totalNum);

    // fp32 路径只需 1 个 fp32 中间缓冲（x 直接参与 Div）；
    // fp16/bf16 路径需要 cast 输入、分母、结果 3 个 fp32 缓冲。
    const int64_t allocElems = ubLength_ + PAD_ELEMS;
    pipe.InitBuffer(inputQueueX, BUFFER_NUM, allocElems * sizeof(T));
    pipe.InitBuffer(outputQueueY, BUFFER_NUM, allocElems * sizeof(T));
    pipe.InitBuffer(fp32D, allocElems * sizeof(float));
    if constexpr (sizeof(T) != 4) {
        pipe.InitBuffer(fp32X, allocElems * sizeof(float));
        pipe.InitBuffer(fp32Y, allocElems * sizeof(float));
    }
}

template <typename T>
__aicore__ inline void Silu<T>::CopyIn(int64_t offset, int64_t currentNum)
{
    LocalTensor<T> xLocal = inputQueueX.template AllocTensor<T>();
    DataCopyExtParams copyParams{1, static_cast<uint32_t>(currentNum * sizeof(T)), 0, 0, 0};
    DataCopyPadExtParams<T> padParams{false, 0, 0, 0};
    DataCopyPad(xLocal, inputGMX[offset], copyParams, padParams);
    inputQueueX.EnQue(xLocal);
}

template <typename T>
__aicore__ inline void Silu<T>::Compute(int64_t currentNum)
{
    LocalTensor<T> xLocal = inputQueueX.template DeQue<T>();
    LocalTensor<T> yLocal = outputQueueY.template AllocTensor<T>();

    LocalTensor<float> d = fp32D.template Get<float>();

    // 计算长度按 32B 对齐向上取整，尾块多算的元素不回写
    const int64_t alignElems = 32 / static_cast<int64_t>(sizeof(T));
    const int64_t nAlign = (currentNum + alignElems - 1) / alignElems * alignElems;
    const uint32_t n = static_cast<uint32_t>(nAlign);

    if constexpr (sizeof(T) == 4) {
        // y = x / (1 + exp(-x))，xLocal/d/yLocal 互不别名
        Muls(d, xLocal, -1.0f, n);
        Exp(d, d, n);
        Adds(d, d, 1.0f, n);
        Div(yLocal, xLocal, d, n);
    } else {
        LocalTensor<float> xf = fp32X.template Get<float>();
        LocalTensor<float> yf = fp32Y.template Get<float>();
        Cast(xf, xLocal, RoundMode::CAST_NONE, n);
        Muls(d, xf, -1.0f, n);
        Exp(d, d, n);
        Adds(d, d, 1.0f, n);
        Div(yf, xf, d, n);
        Cast(yLocal, yf, RoundMode::CAST_RINT, n);
    }

    inputQueueX.FreeTensor(xLocal);
    outputQueueY.EnQue(yLocal);
}

template <typename T>
__aicore__ inline void Silu<T>::CopyOut(int64_t offset, int64_t currentNum)
{
    LocalTensor<T> yLocal = outputQueueY.template DeQue<T>();
    DataCopyExtParams copyParams{1, static_cast<uint32_t>(currentNum * sizeof(T)), 0, 0, 0};
    DataCopyPad(outputGMY[offset], yLocal, copyParams);
    outputQueueY.FreeTensor(yLocal);
}

template <typename T>
__aicore__ inline void Silu<T>::Process()
{
    if (blockLength_ <= 0 || ubLength_ <= 0) {
        return;
    }
    const int64_t base = static_cast<int64_t>(GetBlockIdx()) * blockFactor_;
    for (int64_t offset = 0; offset < blockLength_; offset += ubLength_) {
        const int64_t currentNum = SiluMin(ubLength_, blockLength_ - offset);
        CopyIn(base + offset, currentNum);
        Compute(currentNum);
        CopyOut(base + offset, currentNum);
    }
}

} // namespace NsSilu
#endif // SILU_H
