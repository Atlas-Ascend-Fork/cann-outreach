/*!
 * \file gelu.h
 * \brief Gelu 算子 kernel 类定义
 *
 * y = 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
 *
 * 计算通路（tanh 近似，全链路复合）：
 *   tmpA = x^2                       (Mul)
 *   tmpA = tmpA * x                  (Mul，得到 x^3)
 *   tmpB = Duplicate(0.044715)       (常量广播)
 *   tmpA = tmpA * tmpB               (Mul，得到 0.044715 * x^3)
 *   tmpA = tmpA + x                  (Add，得到 x + 0.044715 * x^3)
 *   tmpB = Duplicate(sqrt(2/pi))     (常量广播)
 *   tmpA = tmpA * tmpB               (Mul，完成多项式内层)
 *   y    = Tanh(tmpA)                (高阶 Tanh，复习挑战 08)
 *   tmpB = Duplicate(1.0)            (常量广播)
 *   y    = y + tmpB                  (Add)
 *   y    = y * x                     (Mul)
 *   tmpB = Duplicate(0.5)            (常量广播)
 *   y    = y * tmpB                  (Mul，完成加权)
 *
 * 临时空间：
 *   - tmpBufA 存多项式/中间结果；
 *   - tmpBufB 先作为常量广播向量，Tanh 时复用为 sharedTmpBuffer（Tanh 要求
 *     src/dst/tmp 三者地址不重叠），Tanh 后再依次广播 1.0 / 0.5。
 *   - tmpBufB 按 2 * sizeof(float) 每元素申请，覆盖 fp16 的 Tanh 临时空间需求
 *     （fp16 计算内部转为 float，需要 2 份 float；fp32 只需 1 份 float）。
 */

#ifndef GELU_H
#define GELU_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "gelu_tiling_data.h"
#include "gelu_tiling_key.h"

namespace NsGelu {

using namespace AscendC;

constexpr int32_t BUFFER_NUM = 2;  // 每队列 buffer 块数（双缓冲）

// tanh 近似公式中的常量
constexpr float GELU_CUBIC_COEF = 0.044715f;          // 0.044715
constexpr float GELU_SQRT_2_OVER_PI = 0.7978845608f;  // sqrt(2/pi)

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
    TBuf<TPosition::VECCALC> tmpBufA;  // 多项式/中间结果
    TBuf<TPosition::VECCALC> tmpBufB;  // 常量广播向量；Tanh 时复用为临时空间

    GlobalTensor<T> inputGMX;
    GlobalTensor<T> outputGMY;

    int64_t blockLength_ = 0;  // 本核负责的元素总数
    int64_t ubLength_ = 0;     // 单次 UB 循环处理的元素数
};

template <typename T>
__aicore__ inline void Gelu<T>::Init(GM_ADDR x, GM_ADDR y, const GeluTilingData* tilingData)
{
    // 多核切分：GM 起始地址按 blockFactor * blockIdx 偏移，尾核按剩余元素数收敛
    const int64_t blockOffset = tilingData->blockFactor * static_cast<int64_t>(GetBlockIdx());
    const int64_t remaining = tilingData->totalNum - blockOffset;
    blockLength_ = remaining > 0 ? (remaining < tilingData->blockFactor ? remaining : tilingData->blockFactor) : 0;

    ubLength_ = tilingData->ubFactor;
    if (ubLength_ <= 0) {
        ubLength_ = 1;
    }
    if (blockLength_ > 0 && ubLength_ > blockLength_) {
        ubLength_ = blockLength_;
    }

    // UB 申请量按 tiling 的 ubFactor 计算（可能大于本核实际 blockLength_），
    // 与 host 侧 UB 预算口径严格一致，避免尾核申请不足。
    int64_t bufferElems = tilingData->ubFactor;
    if (bufferElems <= 0) {
        bufferElems = 1;
    }
    constexpr int64_t alignElem = 32 / sizeof(T);
    bufferElems = (bufferElems + alignElem - 1) / alignElem * alignElem;

    inputGMX.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x) + blockOffset, blockLength_);
    outputGMY.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(y) + blockOffset, blockLength_);

    // 输入/输出两条队列，各 BUFFER_NUM 份，构成 Double Buffer
    pipe.InitBuffer(inputQueueX, BUFFER_NUM, static_cast<uint32_t>(bufferElems * sizeof(T)));
    pipe.InitBuffer(outputQueueY, BUFFER_NUM, static_cast<uint32_t>(bufferElems * sizeof(T)));
    // 多项式中间结果：1 份
    pipe.InitBuffer(tmpBufA, static_cast<uint32_t>(bufferElems * sizeof(T)));
    // 常量广播向量 / Tanh 临时空间：
    //   fp32 的 Tanh 内部需要 1 份 float，fp16 需要 2 份 float，
    //   同时保证常量向量至少有 sizeof(T) 每元素的容量。
    //   Tanh 的临时空间按 32 元素一个 block 取整，小 shape 也必须至少留一个 block。
    constexpr int64_t tanhTmpBytes = (sizeof(T) == sizeof(half)) ? (2 * sizeof(float)) : sizeof(float);
    const int64_t tmpElems = bufferElems > 32 ? bufferElems : 32;
    pipe.InitBuffer(tmpBufB, static_cast<uint32_t>(tmpElems * tanhTmpBytes));
}

template <typename T>
__aicore__ inline void Gelu<T>::CopyIn(int64_t progress, int64_t currentNum)
{
    LocalTensor<T> xLocal = inputQueueX.AllocTensor<T>();
    // 尾块元素数可能不是 32B 对齐，统一用 DataCopyPad 处理，保证尾部不丢数
    DataCopyExtParams copyParams{1, static_cast<uint32_t>(currentNum * sizeof(T)), 0, 0, 0};
    DataCopyPadExtParams<T> padParams{false, 0, 0, 0};
    DataCopyPad(xLocal, inputGMX[progress * ubLength_], copyParams, padParams);
    inputQueueX.EnQue(xLocal);
}

template <typename T>
__aicore__ inline void Gelu<T>::Compute(int64_t currentNum)
{
    LocalTensor<T> xLocal = inputQueueX.DeQue<T>();
    LocalTensor<T> yLocal = outputQueueY.AllocTensor<T>();
    LocalTensor<T> tmpA = tmpBufA.Get<T>();
    LocalTensor<T> tmpB = tmpBufB.Get<T>();
    const uint32_t count = static_cast<uint32_t>(currentNum);

    // tmpA = x^3
    AscendC::Mul(tmpA, xLocal, xLocal, count);
    AscendC::Mul(tmpA, tmpA, xLocal, count);
    // tmpA = 0.044715 * x^3
    AscendC::Duplicate(tmpB, static_cast<T>(GELU_CUBIC_COEF), count);
    AscendC::Mul(tmpA, tmpA, tmpB, count);
    // tmpA = x + 0.044715 * x^3
    AscendC::Add(tmpA, tmpA, xLocal, count);
    // tmpA = sqrt(2/pi) * (x + 0.044715 * x^3)
    AscendC::Duplicate(tmpB, static_cast<T>(GELU_SQRT_2_OVER_PI), count);
    AscendC::Mul(tmpA, tmpA, tmpB, count);
    // y = tanh(tmpA)；tmpB 同时作为 Tanh 的 sharedTmpBuffer（与 src/dst 不重叠）
    AscendC::Tanh<T, false>(yLocal, tmpA, tmpB.template ReinterpretCast<uint8_t>(), count);
    // y = (y + 1) * x * 0.5
    AscendC::Duplicate(tmpB, static_cast<T>(1.0f), count);
    AscendC::Add(yLocal, yLocal, tmpB, count);
    AscendC::Mul(yLocal, yLocal, xLocal, count);
    AscendC::Duplicate(tmpB, static_cast<T>(0.5f), count);
    AscendC::Mul(yLocal, yLocal, tmpB, count);

    inputQueueX.FreeTensor(xLocal);
    outputQueueY.EnQue(yLocal);
}

template <typename T>
__aicore__ inline void Gelu<T>::CopyOut(int64_t progress, int64_t currentNum)
{
    LocalTensor<T> yLocal = outputQueueY.DeQue<T>();
    DataCopyExtParams copyParams{1, static_cast<uint32_t>(currentNum * sizeof(T)), 0, 0, 0};
    DataCopyPad(outputGMY[progress * ubLength_], yLocal, copyParams);
    outputQueueY.FreeTensor(yLocal);
}

template <typename T>
__aicore__ inline void Gelu<T>::Process()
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

} // namespace NsGelu
#endif // GELU_H
