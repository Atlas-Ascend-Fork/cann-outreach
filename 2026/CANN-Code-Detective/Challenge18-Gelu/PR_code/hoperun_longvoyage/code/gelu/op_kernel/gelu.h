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
    TBuf<QuePosition::VECCALC> tmpBufX;  // half 模式: x 的 float 副本
    TBuf<QuePosition::VECCALC> tmpBufT1; // half 模式: 中间结果（float）

    GlobalTensor<T> inputGMX;
    GlobalTensor<T> outputGMY;

    int64_t blockLength_ = 0;
    int64_t ubLength_ = 0;
};

// Gelu(tanh 近似): y = 0.5 * x * (1 + tanh(K * (x + B * x^3)))
//   恒等变形为 y = x * sigmoid(2K * (x + B * x^3))，只用 Exp/Div 实现（K=sqrt(2/pi), B=0.044715）
template <typename T>
__aicore__ inline void Gelu<T>::Init(GM_ADDR x, GM_ADDR y, const GeluTilingData* tilingData)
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
    // half 模式需 float 中间量做高精度计算（golden 为 fp64 计算后转 dtype，half 中间量舍入会超容差）
    if constexpr (sizeof(T) == 2) {
        pipe.InitBuffer(tmpBufX, ubLength_ * sizeof(float));
        pipe.InitBuffer(tmpBufT1, ubLength_ * sizeof(float));
    }
}

template <typename T>
__aicore__ inline void Gelu<T>::CopyIn(int64_t progress, int64_t currentNum)
{
    LocalTensor<T> xLocal = inputQueueX.AllocTensor<T>();
    // DataCopyPad 支持任意长度尾块：UB 侧自动补 dummy 保证 32B 对齐，不污染有效数据
    // DataCopyExtParams 五参构造：{blockCount, blockLen(字节), srcStride, dstStride, rightPadding=0}
    DataCopyExtParams params{1, static_cast<uint32_t>(currentNum * sizeof(T)), 0, 0, 0};
    DataCopyPadExtParams<T> padParams{false, 0, 0, 0};
    DataCopyPad(xLocal, inputGMX[progress * ubLength_], params, padParams);
    inputQueueX.EnQue(xLocal);
}

template <typename T>
__aicore__ inline void Gelu<T>::Compute(int64_t currentNum)
{
    // Gelu(tanh 近似): y = 0.5 * x * (1 + tanh(K * (x + B * x^3)))
    //   = x * sigmoid(2K * (x + B * x^3)) = x / (1 + exp(-2K * (x + B * x^3)))
    constexpr float COEF_2K = 1.5957691216057308f; // 2 * sqrt(2/pi)
    constexpr float COEF_B  = 0.044715f;
    LocalTensor<T> xLocal = inputQueueX.DeQue<T>();
    LocalTensor<T> yLocal = outputQueueY.AllocTensor<T>();
    if constexpr (sizeof(T) == 4) {
        AscendC::Mul(yLocal, xLocal, xLocal, currentNum);
        AscendC::Mul(yLocal, xLocal, yLocal, currentNum);
        AscendC::Muls(yLocal, yLocal, COEF_B, currentNum);
        AscendC::Add(yLocal, xLocal, yLocal, currentNum);
        AscendC::Muls(yLocal, yLocal, -COEF_2K, currentNum);
        AscendC::Exp(yLocal, yLocal, currentNum);
        AscendC::Adds(yLocal, yLocal, (T)1, currentNum);
        AscendC::Div(yLocal, xLocal, yLocal, currentNum);
    } else {
        LocalTensor<float> xF = tmpBufX.Get<float>();
        LocalTensor<float> t1 = tmpBufT1.Get<float>();
        AscendC::Cast(xF, xLocal, AscendC::RoundMode::CAST_NONE, currentNum);
        AscendC::Mul(t1, xF, xF, currentNum);
        AscendC::Mul(t1, xF, t1, currentNum);
        AscendC::Muls(t1, t1, COEF_B, currentNum);
        AscendC::Add(t1, xF, t1, currentNum);
        AscendC::Muls(t1, t1, -COEF_2K, currentNum);
        AscendC::Exp(t1, t1, currentNum);
        AscendC::Adds(t1, t1, 1.0f, currentNum);
        AscendC::Div(t1, xF, t1, currentNum);
        AscendC::Cast(yLocal, t1, AscendC::RoundMode::CAST_RINT, currentNum);
    }
    outputQueueY.EnQue<T>(yLocal);
    inputQueueX.FreeTensor(xLocal);
}

template <typename T>
__aicore__ inline void Gelu<T>::CopyOut(int64_t progress, int64_t currentNum)
{
    LocalTensor<T> yLocal = outputQueueY.DeQue<T>();
    // UB->GM：框架自动补假数据对齐 UB，写 GM 时自动丢弃，仅写 currentNum*sizeof(T) 字节
    DataCopyExtParams params{1, static_cast<uint32_t>(currentNum * sizeof(T)), 0, 0, 0};
    DataCopyPad(outputGMY[progress * ubLength_], yLocal, params);
    outputQueueY.FreeTensor(yLocal);
}

template <typename T>
__aicore__ inline void Gelu<T>::Process()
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

} // namespace NsGelu
#endif // GELU_H
