/*!
 * \file leakyrelu.h
 * \brief Leakyrelu 算子 kernel 类定义
 */

#ifndef LEAKYRELU_H
#define LEAKYRELU_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "leakyrelu_tiling_data.h"
#include "leakyrelu_tiling_key.h"

namespace NsLeakyrelu {

using namespace AscendC;

constexpr int32_t BUFFER_NUM = 2;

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

private:
    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueueX;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outputQueueY;
    TBuf<QuePosition::VECCALC> xFloatBuf;  // half 场景：输入转 float 的中间缓冲
    TBuf<QuePosition::VECCALC> yFloatBuf;  // half 场景：输出转回 half 前的中间缓冲

    GlobalTensor<T> inputGMX;
    GlobalTensor<T> outputGMY;

    float negativeSlope_ = 0.01;
    int64_t elemsPerBlock_ = 0;   // 一个 32B block 容纳的元素数
    int64_t perCoreBlocks_ = 0;   // 每核均分的 block 数
    int64_t tailBlocks_ = 0;      // 前 tailBlocks_ 个核各多拿 1 个 block
    int64_t ubFactor_ = 0;        // 每次 UB 循环处理的元素数
    int64_t coreStartNum_ = 0;    // 本核起始元素偏移（32B 对齐）
    int64_t coreNums_ = 0;        // 本核处理元素总量（32B 对齐）
};

template <typename T>
__aicore__ inline void Leakyrelu<T>::Init(GM_ADDR x, GM_ADDR y, const LeakyreluTilingData* tilingData)
{
    negativeSlope_ = tilingData->negative_slope;
    elemsPerBlock_ = tilingData->elemsPerBlock;
    perCoreBlocks_ = tilingData->perCoreBlocks;
    tailBlocks_ = tilingData->tailBlocks;
    ubFactor_ = tilingData->ubFactor;

    inputGMX.SetGlobalBuffer((__gm__ T*)x);
    outputGMY.SetGlobalBuffer((__gm__ T*)y);

    // 解出本核处理范围：前 tailBlocks_ 个核各多拿 1 个 block，起始偏移保持 32B 对齐
    int64_t blockIdx = GetBlockIdx();
    bool hasTail = blockIdx < tailBlocks_;
    int64_t coreBlocks = perCoreBlocks_ + (hasTail ? 1 : 0);
    coreStartNum_ = (blockIdx * perCoreBlocks_ + (hasTail ? blockIdx : tailBlocks_)) * elemsPerBlock_;
    coreNums_ = coreBlocks * elemsPerBlock_;

    pipe.InitBuffer(inputQueueX, BUFFER_NUM, static_cast<uint32_t>(ubFactor_ * sizeof(T)));
    pipe.InitBuffer(outputQueueY, BUFFER_NUM, static_cast<uint32_t>(ubFactor_ * sizeof(T)));
    if constexpr (IsSameType<T, half>::value) {
        pipe.InitBuffer(xFloatBuf, static_cast<uint32_t>(ubFactor_ * sizeof(float)));
        pipe.InitBuffer(yFloatBuf, static_cast<uint32_t>(ubFactor_ * sizeof(float)));
    }
}

template <typename T>
__aicore__ inline void Leakyrelu<T>::CopyIn(int64_t progress, int64_t currentNum)
{
    LocalTensor<T> xLocal = inputQueueX.AllocTensor<T>();
    int64_t offset = coreStartNum_ + progress * ubFactor_;
    DataCopy(xLocal, inputGMX[offset], static_cast<uint32_t>(currentNum));
    inputQueueX.EnQue(xLocal);
}

template <typename T>
__aicore__ inline void Leakyrelu<T>::Compute(int64_t currentNum)
{
    LocalTensor<T> xLocal = inputQueueX.DeQue<T>();
    LocalTensor<T> yLocal = outputQueueY.AllocTensor<T>();
    if constexpr (IsSameType<T, half>::value) {
        // half 精度不足，先升维 float 计算，结果再转回 half
        LocalTensor<float> xFloat = xFloatBuf.Get<float>();
        LocalTensor<float> yFloat = yFloatBuf.Get<float>();
        Cast(xFloat, xLocal, RoundMode::CAST_NONE, static_cast<uint32_t>(currentNum));
        LeakyRelu<float>(yFloat, xFloat, negativeSlope_, static_cast<uint32_t>(currentNum));
        Cast(yLocal, yFloat, RoundMode::CAST_RINT, static_cast<uint32_t>(currentNum));
    } else {
        LeakyRelu<T>(yLocal, xLocal, negativeSlope_, static_cast<uint32_t>(currentNum));
    }
    inputQueueX.FreeTensor(xLocal);
    outputQueueY.EnQue(yLocal);
}

template <typename T>
__aicore__ inline void Leakyrelu<T>::CopyOut(int64_t progress, int64_t currentNum)
{
    LocalTensor<T> yLocal = outputQueueY.DeQue<T>();
    int64_t offset = coreStartNum_ + progress * ubFactor_;
    DataCopy(outputGMY[offset], yLocal, static_cast<uint32_t>(currentNum));
    outputQueueY.FreeTensor(yLocal);
}

template <typename T>
__aicore__ inline void Leakyrelu<T>::Process()
{
    if (coreNums_ == 0) {
        return;
    }
    int64_t loopCount = (coreNums_ + ubFactor_ - 1) / ubFactor_;
    for (int64_t i = 0; i < loopCount; i++) {
        int64_t currentNum = coreNums_ - i * ubFactor_;
        if (currentNum > ubFactor_) {
            currentNum = ubFactor_;
        }
        CopyIn(i, currentNum);
        Compute(currentNum);
        CopyOut(i, currentNum);
    }
}

} // namespace NsLeakyrelu
#endif // LEAKYRELU_H
