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
constexpr float GELU_TANH_COEFF = 0.7978845608028654f; // sqrt(2/pi)
constexpr float GELU_TANH_INNER_COEFF = 0.044715f;     // 三次项系数
constexpr float GELU_HALF_COEFF = 0.5f;
constexpr float GELU_ONE = 1.0f;

template <typename T>
class Gelu {
public:
    __aicore__ inline Gelu() {}

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, const GeluTilingData* tilingData)
    {
        int64_t blockIdx = static_cast<int64_t>(GetBlockIdx());
        int64_t totalNum = tilingData->totalNum;
        int64_t blockFactor = tilingData->blockFactor;
        int64_t startOffset = blockIdx * blockFactor;
        blockLength_ = 0;
        if (startOffset < totalNum) {
            int64_t remain = totalNum - startOffset;
            blockLength_ = remain < blockFactor ? remain : blockFactor;
        }

        // 单次 UB 处理量做兜底保护，防御异常 tiling 输入
        tileLength_ = tilingData->ubFactor;
        if (tileLength_ <= 0) {
            tileLength_ = GELU_ALIGN_NUM;
        } else if (tileLength_ > GELU_MAX_UB_TILE) {
            tileLength_ = GELU_MAX_UB_TILE;
        }

        inputGMX.SetGlobalBuffer((__gm__ T*)x + startOffset, blockLength_);
        outputGMY.SetGlobalBuffer((__gm__ T*)y + startOffset, blockLength_);

        pipe.InitBuffer(inputQueueX, BUFFER_NUM, tileLength_ * sizeof(T));
        pipe.InitBuffer(outputQueueY, BUFFER_NUM, tileLength_ * sizeof(T));
        pipe.InitBuffer(calcBuf1, tileLength_ * sizeof(float));
        pipe.InitBuffer(calcBuf2, tileLength_ * sizeof(float));
        if constexpr (sizeof(T) == sizeof(half)) {
            pipe.InitBuffer(calcBuf3, tileLength_ * sizeof(float));
        }
    }

    __aicore__ inline void Process()
    {
        if (blockLength_ <= 0) {
            return;
        }
        int64_t loopCount = (blockLength_ + tileLength_ - 1) / tileLength_;
        for (int64_t i = 0; i < loopCount; i++) {
            int64_t currentNum = blockLength_ - i * tileLength_;
            if (currentNum > tileLength_) {
                currentNum = tileLength_;
            }
            CopyIn(i, currentNum);
            Compute(currentNum);
            CopyOut(i, currentNum);
        }
    }

private:
    __aicore__ inline void CopyIn(int64_t progress, int64_t currentNum)
    {
        LocalTensor<T> xLocal = inputQueueX.AllocTensor<T>();
        int64_t gmOffset = progress * tileLength_;
        uint32_t cpBytes = static_cast<uint32_t>(currentNum * static_cast<int64_t>(sizeof(T)));
        if (cpBytes % 32 == 0) {
            DataCopy(xLocal, inputGMX[gmOffset], currentNum);
        } else {
            // 尾块非 32B 对齐时使用 DataCopyPad，避免越界读写
            DataCopyPadExtParams<T> padParams = {true, 0, 0, 0};
            DataCopyExtParams extParams = {1, cpBytes, 0, 0, 0};
            DataCopyPad(xLocal, inputGMX[gmOffset], extParams, padParams);
        }
        inputQueueX.EnQue(xLocal);
    }

    __aicore__ inline void Compute(int64_t currentNum)
    {
        LocalTensor<T> xLocal = inputQueueX.DeQue<T>();
        LocalTensor<T> yLocal = outputQueueY.AllocTensor<T>();
        int32_t count = static_cast<int32_t>(currentNum);
        if constexpr (sizeof(T) == sizeof(float)) {
            // fp32 路径：y = 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
            LocalTensor<float> tmp1 = calcBuf1.Get<float>();
            LocalTensor<float> tmp2 = calcBuf2.Get<float>();
            Mul(tmp1, xLocal, xLocal, count);               // x^2
            Mul(tmp1, tmp1, xLocal, count);                 // x^3
            Muls(tmp1, tmp1, GELU_TANH_INNER_COEFF, count); // 0.044715 * x^3
            Add(tmp1, tmp1, xLocal, count);                 // x + 0.044715 * x^3
            Muls(tmp1, tmp1, GELU_TANH_COEFF, count);       // sqrt(2/pi) * (...)
            Tanh(tmp2, tmp1, count);
            Adds(tmp2, tmp2, GELU_ONE, count);              // 1 + tanh
            Mul(yLocal, xLocal, tmp2, count);               // x * (1 + tanh)
            Muls(yLocal, yLocal, GELU_HALF_COEFF, count);   // 0.5 * ...
        } else {
            // fp16 路径：提升到 fp32 计算保证精度，结果按最近偶数舍回 fp16
            LocalTensor<float> xFp32 = calcBuf1.Get<float>();
            LocalTensor<float> tmp1 = calcBuf2.Get<float>();
            LocalTensor<float> tmp2 = calcBuf3.Get<float>();
            Cast(xFp32, xLocal, RoundMode::CAST_NONE, count);
            Mul(tmp1, xFp32, xFp32, count);                 // x^2
            Mul(tmp1, tmp1, xFp32, count);                  // x^3
            Muls(tmp1, tmp1, GELU_TANH_INNER_COEFF, count);
            Add(tmp1, tmp1, xFp32, count);
            Muls(tmp1, tmp1, GELU_TANH_COEFF, count);
            Tanh(tmp2, tmp1, count);
            Adds(tmp2, tmp2, GELU_ONE, count);
            Mul(tmp2, xFp32, tmp2, count);
            Muls(tmp2, tmp2, GELU_HALF_COEFF, count);
            Cast(yLocal, tmp2, RoundMode::CAST_RINT, count);
        }
        outputQueueY.EnQue<T>(yLocal);
        inputQueueX.FreeTensor(xLocal);
    }

    __aicore__ inline void CopyOut(int64_t progress, int64_t currentNum)
    {
        LocalTensor<T> yLocal = outputQueueY.DeQue<T>();
        int64_t gmOffset = progress * tileLength_;
        uint32_t cpBytes = static_cast<uint32_t>(currentNum * static_cast<int64_t>(sizeof(T)));
        if (cpBytes % 32 == 0) {
            DataCopy(outputGMY[gmOffset], yLocal, currentNum);
        } else {
            DataCopyExtParams extParams = {1, cpBytes, 0, 0, 0};
            DataCopyPad(outputGMY[gmOffset], yLocal, extParams);
        }
        outputQueueY.FreeTensor(yLocal);
    }

private:
    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueueX;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outputQueueY;
    TBuf<TPosition::VECCALC> calcBuf1;
    TBuf<TPosition::VECCALC> calcBuf2;
    TBuf<TPosition::VECCALC> calcBuf3;

    GlobalTensor<T> inputGMX;
    GlobalTensor<T> outputGMY;

    int64_t blockLength_ = 0; // 本核实际处理的元素数量
    int64_t tileLength_ = 0;  // 单次 UB 循环处理的元素数量
};

} // namespace NsGelu
#endif // GELU_H