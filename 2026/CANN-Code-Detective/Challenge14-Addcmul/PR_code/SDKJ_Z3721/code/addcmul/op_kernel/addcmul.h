/*!
 * \file addcmul.h
 * \brief Addcmul 算子 kernel 类定义
 *
 * y = input + value * x1 * x2
 * 三路 GM 输入按 block/UB 两级切分，DataCopyPad 处理非 32B 对齐尾块，
 * 输出只写 currentNum 个元素。
 */

#ifndef ADDCMUL_H
#define ADDCMUL_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "addcmul_tiling_data.h"
#include "addcmul_tiling_key.h"

namespace NsAddcmul {

using namespace AscendC;

constexpr int32_t BUFFER_NUM = 2;

template <typename T>
class Addcmul {
public:
    __aicore__ inline Addcmul(){};

    __aicore__ inline void Init(GM_ADDR input, GM_ADDR x1, GM_ADDR x2, GM_ADDR y,
                                const AddcmulTilingData* tilingData);
    __aicore__ inline void Process();

private:
    __aicore__ inline void CopyIn(int64_t progress, int64_t currentNum);
    __aicore__ inline void Compute(int64_t currentNum);
    __aicore__ inline void CopyOut(int64_t progress, int64_t currentNum);

private:
    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueueInput;
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueueX1;
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueueX2;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outputQueueY;
    TBuf<QuePosition::VECCALC> tmpBuffer;
    TBuf<QuePosition::VECCALC> castTmpBuffer;

    GlobalTensor<T> inputGMInput;
    GlobalTensor<T> inputGMX1;
    GlobalTensor<T> inputGMX2;
    GlobalTensor<T> outputGMY;

    int64_t blockLength_ = 0;
    int64_t ubLength_ = 0;
    float value_ = 1.0f;
};

template <typename T>
__aicore__ inline void Addcmul<T>::Init(GM_ADDR input, GM_ADDR x1, GM_ADDR x2, GM_ADDR y,
                                        const AddcmulTilingData* tilingData)
{
    if (tilingData == nullptr) {
        AscendC::Trap();
        return;
    }
    const int64_t totalNum = tilingData->totalNum;
    // 非法 tiling 必须显式失败：静默截断会让每个核的 GM 偏移错位并写坏相邻元素。
    if (totalNum < 0 || tilingData->blockFactor <= 0 || tilingData->ubFactor <= 0) {
        AscendC::Trap();
        return;
    }
    value_ = tilingData->value;
    if (totalNum == 0) {
        return; // 空张量：每核都无任务，launch 仍按 blockDim 正常执行
    }
    const int64_t coreOffset = static_cast<int64_t>(GetBlockIdx()) * tilingData->blockFactor;
    if (coreOffset >= totalNum) {
        return; // 元素数少于核数时，多出来的核空闲
    }
    const int64_t remaining = totalNum - coreOffset;
    blockLength_ = remaining < tilingData->blockFactor ? remaining : tilingData->blockFactor;
    ubLength_ = tilingData->ubFactor;

    inputGMInput.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(input) + coreOffset, blockLength_);
    inputGMX1.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x1) + coreOffset, blockLength_);
    inputGMX2.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x2) + coreOffset, blockLength_);
    outputGMY.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(y) + coreOffset, blockLength_);

    pipe.InitBuffer(inputQueueInput, BUFFER_NUM, static_cast<uint32_t>(ubLength_ * sizeof(T)));
    pipe.InitBuffer(inputQueueX1, BUFFER_NUM, static_cast<uint32_t>(ubLength_ * sizeof(T)));
    pipe.InitBuffer(inputQueueX2, BUFFER_NUM, static_cast<uint32_t>(ubLength_ * sizeof(T)));
    pipe.InitBuffer(outputQueueY, BUFFER_NUM, static_cast<uint32_t>(ubLength_ * sizeof(T)));
    if constexpr (sizeof(T) == 2) {
        // half/bf16 走 fp32 中间计算：两份 fp32 临时区（乘积 + 输入/操作数复用）
        pipe.InitBuffer(tmpBuffer, static_cast<uint32_t>(ubLength_ * sizeof(float)));
        pipe.InitBuffer(castTmpBuffer, static_cast<uint32_t>(ubLength_ * sizeof(float)));
    } else {
        // 乘积/缩放中间结果放在 VECCALC，避免把 VECOUT 队列 buffer 当作计算源
        pipe.InitBuffer(tmpBuffer, static_cast<uint32_t>(ubLength_ * sizeof(T)));
    }
}

template <typename T>
__aicore__ inline void Addcmul<T>::CopyIn(int64_t progress, int64_t currentNum)
{
    LocalTensor<T> input = inputQueueInput.AllocTensor<T>();
    LocalTensor<T> x1 = inputQueueX1.AllocTensor<T>();
    LocalTensor<T> x2 = inputQueueX2.AllocTensor<T>();
    DataCopyExtParams copyParams{1, static_cast<uint32_t>(currentNum * sizeof(T)), 0, 0, 0};
    DataCopyPadExtParams<T> padParams{true, 0, 0, static_cast<T>(0)};
    DataCopyPad(input, inputGMInput[progress], copyParams, padParams);
    DataCopyPad(x1, inputGMX1[progress], copyParams, padParams);
    DataCopyPad(x2, inputGMX2[progress], copyParams, padParams);
    inputQueueInput.EnQue(input);
    inputQueueX1.EnQue(x1);
    inputQueueX2.EnQue(x2);
}

template <typename T>
__aicore__ inline void Addcmul<T>::Compute(int64_t currentNum)
{
    LocalTensor<T> input = inputQueueInput.DeQue<T>();
    LocalTensor<T> x1 = inputQueueX1.DeQue<T>();
    LocalTensor<T> x2 = inputQueueX2.DeQue<T>();
    LocalTensor<T> y = outputQueueY.AllocTensor<T>();

    // 以 32B 元素边界向上取整参与计算：DataCopyPad 已把尾块剩余位置补 0，
    // 不会读到 UB 中的脏数据；CopyOut 仍只写 currentNum 个元素。
    constexpr int64_t alignElements = 32 / static_cast<int64_t>(sizeof(T));
    const int64_t alignedNum = (currentNum + alignElements - 1) / alignElements * alignElements;
    const uint32_t count = static_cast<uint32_t>(alignedNum);

    // y = input + value * x1 * x2
    if constexpr (sizeof(T) == 2) {
        // fp16 用 fp32 中间精度计算再一次舍入回 fp16，和 reference 的
        // “float64 中间计算、最后一次性转回”语义最接近，也避免半精度乘法的
        // 中间舍入在大数值上超出 1% 相对容差。
        LocalTensor<float> prod = tmpBuffer.Get<float>();
        LocalTensor<float> oper = castTmpBuffer.Get<float>();
        Cast(prod, x1, RoundMode::CAST_NONE, count);
        Cast(oper, x2, RoundMode::CAST_NONE, count);
        Mul(prod, prod, oper, count);
        Muls(prod, prod, value_, count);
        Cast(oper, input, RoundMode::CAST_NONE, count);
        Add(prod, prod, oper, count);
        Cast(y, prod, RoundMode::CAST_RINT, count);
    } else {
        LocalTensor<T> tmp = tmpBuffer.Get<T>();
        Mul(tmp, x1, x2, count);
        Muls(tmp, tmp, static_cast<T>(value_), count);
        Add(y, tmp, input, count);
    }

    outputQueueY.EnQue(y);
    inputQueueInput.FreeTensor(input);
    inputQueueX1.FreeTensor(x1);
    inputQueueX2.FreeTensor(x2);
}

template <typename T>
__aicore__ inline void Addcmul<T>::CopyOut(int64_t progress, int64_t currentNum)
{
    LocalTensor<T> y = outputQueueY.DeQue<T>();
    DataCopyExtParams copyParams{1, static_cast<uint32_t>(currentNum * sizeof(T)), 0, 0, 0};
    DataCopyPad(outputGMY[progress], y, copyParams);
    outputQueueY.FreeTensor(y);
}

template <typename T>
__aicore__ inline void Addcmul<T>::Process()
{
    if (blockLength_ <= 0 || ubLength_ <= 0) {
        return;
    }
    for (int64_t progress = 0; progress < blockLength_;) {
        const int64_t remaining = blockLength_ - progress;
        const int64_t currentNum = remaining < ubLength_ ? remaining : ubLength_;
        CopyIn(progress, currentNum);
        Compute(currentNum);
        CopyOut(progress, currentNum);
        progress += currentNum;
    }
}

} // namespace NsAddcmul
#endif // ADDCMUL_H
