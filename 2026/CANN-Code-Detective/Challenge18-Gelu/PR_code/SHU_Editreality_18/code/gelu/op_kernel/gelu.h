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

constexpr int32_t BUFFER_NUM = 1;
constexpr float GELU_ALPHA = 0.044715f;
constexpr float GELU_BETA = 0.79788456f;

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
    __aicore__ inline void ComputeFloat(LocalTensor<float> x, LocalTensor<float> y, int32_t count);

private:
    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueueX;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outputQueueY;

    GlobalTensor<T> inputGMX;
    GlobalTensor<T> outputGMY;

    // 多项式计算的临时空间
    TBuf<TPosition::VECCALC> tmpBuf;

    // FP16 转 FP32 时使用的临时空间
    TBuf<TPosition::VECCALC> xFloatBuf;
    TBuf<TPosition::VECCALC> yFloatBuf;

    int64_t blockLength_ = 0;
    int64_t ubLength_ = 0;
};

// TODO: 实现具体的 kernel 逻辑
template <typename T>
__aicore__ inline void Gelu<T>::Init(GM_ADDR x, GM_ADDR y, const GeluTilingData* tilingData)
{
    // TODO: 实现 Init 逻辑
    int64_t totalNum = tilingData->totalNum;
    int64_t blockFactor = tilingData->blockFactor;
    ubLength_ = tilingData->ubFactor;

    // 计算当前核的数据起始位置
    int64_t offset = static_cast<int64_t>(GetBlockIdx()) * blockFactor;
    if (offset >= totalNum || ubLength_ <= 0) {
        return;
    }
    // 防止最后一个核访问越界
    int64_t remain = totalNum - offset;
    blockLength_ = remain < blockFactor ? remain : blockFactor;

    // 绑定当前核负责的 GM 空间
    inputGMX.SetGlobalBuffer((__gm__ T*)x + offset, blockLength_);
    outputGMY.SetGlobalBuffer((__gm__ T*)y + offset, blockLength_);

    // 初始化输入、输出队列
    pipe.InitBuffer(inputQueueX, BUFFER_NUM, ubLength_ * sizeof(T));
    pipe.InitBuffer(outputQueueY, BUFFER_NUM, ubLength_ * sizeof(T));

    // 初始化 float 类型的临时计算空间
    pipe.InitBuffer(tmpBuf, ubLength_ * sizeof(float));

    // 只有 FP16 分支需要额外的类型转换空间
    if constexpr (sizeof(T) == sizeof(half)) {
        pipe.InitBuffer(xFloatBuf, ubLength_ * sizeof(float));
        pipe.InitBuffer(yFloatBuf, ubLength_ * sizeof(float));
    }
}

template <typename T>
__aicore__ inline void Gelu<T>::CopyIn(int64_t progress, int64_t currentNum)
{
    // TODO: 实现 CopyIn 逻辑
    LocalTensor<T> xLocal = inputQueueX.AllocTensor<T>();
    int64_t offset = progress * ubLength_;
    uint32_t bytes = static_cast<uint32_t>(currentNum * sizeof(T));

    // 对齐数据直接搬运
    if (bytes % 32 == 0) {
        DataCopy(xLocal, inputGMX[offset], currentNum);
    } else {
        // 非对齐尾块搬运
        DataCopyExtParams copyParams{1, bytes, 0, 0, 0};
        uint8_t rightPadding = static_cast<uint8_t>((32 - bytes % 32) / sizeof(T));
        DataCopyPadExtParams<T> padParams{
            true, 0, rightPadding, static_cast<T>(0)
        };
        DataCopyPad(xLocal, inputGMX[offset], copyParams, padParams);
    }

    inputQueueX.EnQue(xLocal);
}

// FP32 GELU 核心计算
template <typename T>
__aicore__ inline void Gelu<T>::ComputeFloat(
    LocalTensor<float> x,
    LocalTensor<float> y,
    int32_t count)
{
    LocalTensor<float> tmp = tmpBuf.Get<float>();

    // 1. tmp = x^2
    Mul(tmp, x, x, count);

    // 2. tmp = x^3
    Mul(tmp, tmp, x, count);

    // 3. tmp = 0.044715 * x^3
    Muls(tmp, tmp, GELU_ALPHA, count);

    // 4. tmp = x + 0.044715 * x^3
    Add(tmp, tmp, x, count);

    // 5. tmp = sqrt(2/pi) * (x + 0.044715*x^3)
    Muls(tmp, tmp, GELU_BETA, count);

    // 6. y = tanh(tmp)
    Tanh(y, tmp, static_cast<uint32_t>(count));

    // 7. y = 1 + tanh(tmp)
    Adds(y, y, 1.0f, count);

    // 8. y = 0.5 * (1 + tanh(tmp))
    Muls(y, y, 0.5f, count);

    // 9. y = 0.5 * x * (1 + tanh(tmp))
    Mul(y, y, x, count);
}

template <typename T>
__aicore__ inline void Gelu<T>::Compute(int64_t currentNum)
{
    // TODO: 实现 Compute 逻辑
    LocalTensor<T> xLocal = inputQueueX.DeQue<T>();
    LocalTensor<T> yLocal = outputQueueY.AllocTensor<T>();

    int32_t count = static_cast<int32_t>(currentNum);

    if constexpr (sizeof(T) == sizeof(half)) {
        // FP16 转 FP32
        LocalTensor<float> xFloat = xFloatBuf.Get<float>();
        LocalTensor<float> yFloat = yFloatBuf.Get<float>();
        Cast(xFloat, xLocal, RoundMode::CAST_NONE, count);
        PipeBarrier<PIPE_V>();

        // 以 FP32 精度计算
        ComputeFloat(xFloat, yFloat, count);

        // FP32 转回 FP16
        Cast(yLocal, yFloat, RoundMode::CAST_RINT, count);

    } else {
        // FP32 直接计算，不需要 Cast
        ComputeFloat(xLocal, yLocal, count);
    }

    outputQueueY.EnQue(yLocal);
    inputQueueX.FreeTensor(xLocal);
}

template <typename T>
__aicore__ inline void Gelu<T>::CopyOut(int64_t progress, int64_t currentNum)
{
    // TODO: 实现 CopyOut 逻辑
    LocalTensor<T> yLocal = outputQueueY.DeQue<T>();
    int64_t offset = progress * ubLength_;
    uint32_t bytes = static_cast<uint32_t>(currentNum * sizeof(T));
    if (bytes % 32 == 0) {
        DataCopy(outputGMY[offset], yLocal, currentNum);
    } else {
        DataCopyExtParams copyParams{
            1, bytes, 0, 0, 0
        };
        DataCopyPad(outputGMY[offset], yLocal, copyParams);
    }

    outputQueueY.FreeTensor(yLocal);
}

template <typename T>
__aicore__ inline void Gelu<T>::Process()
{
    // TODO: 实现 Process 逻辑
    int64_t loopCount = (blockLength_ + ubLength_ - 1) / ubLength_;

    for (int64_t i = 0; i < loopCount; i++) {
        int64_t remain = blockLength_ - i * ubLength_;
        int64_t currentNum = remain < ubLength_ ? remain : ubLength_;
        CopyIn(i, currentNum);
        Compute(currentNum);
        CopyOut(i, currentNum);
    }
}

} // namespace NsGelu
#endif // GELU_H
