/*!
 * \file softmax.h
 * \brief Softmax 算子 kernel 类定义
 */

#ifndef SOFTMAX_H
#define SOFTMAX_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "softmax_tiling_data.h"
#include "softmax_tiling_key.h"

#include <type_traits>

namespace NsSoftmax {

using namespace AscendC;

constexpr int32_t BUFFER_NUM = 2;
constexpr uint32_t SCALAR_BUF_SIZE = 32;

// 模板 TilingData 只有 totalNum / blockFactor / ubFactor 三个 int64 字段，
// host 与 kernel 约定按 32 位通道打包（见 op_host/softmax_tiling.cpp）：
//   blockFactor 字段：低 32 位 = 每核处理数 blockFactor，高 32 位 = 轴长 axisSize
//   ubFactor    字段：低 32 位 = UB 分块 ubFactor，    高 32 位 = innerSize
//   totalNum    字段：bit62 = bf16 标志（bf16 与 half 共用 MODE_0 模板），
//                     低 62 位 = 真实总元素数，outerSize 由 totalNum / (axisSize * innerSize) 还原
constexpr int64_t TOTAL_NUM_MASK = 0x3FFFFFFFFFFFFFFFLL;
constexpr int64_t BF16_FLAG = 0x4000000000000000LL;

__aicore__ inline int64_t Low32(int64_t value)
{
    return static_cast<int64_t>(static_cast<uint64_t>(value) & 0xFFFFFFFFULL);
}

__aicore__ inline int64_t High32(int64_t value)
{
    return static_cast<int64_t>((static_cast<uint64_t>(value) >> 32) & 0xFFFFFFFFULL);
}

template <typename T>
class Softmax {
public:
    __aicore__ inline Softmax(){};

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, const SoftmaxTilingData* tilingData);
    __aicore__ inline void Process();

private:
    // 尾轴场景：每个 work 是一条长度为 axisSize 的连续行
    __aicore__ inline void ProcessContiguousRow(int64_t row);
    // 非尾轴场景：每个 work 是一个 outer 切片，切片内 data[k][j] 连续存放
    __aicore__ inline void ProcessStridedOuter(int64_t outerIndex);
    __aicore__ inline void LoadChunk(int64_t gmOffset, int32_t count);
    __aicore__ inline float ChunkMax(int32_t count);
    __aicore__ inline float ChunkExpSum(int32_t count, float maxValue);

private:
    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueueX;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outputQueueY;
    TBuf<TPosition::VECCALC> expBuf_;
    TBuf<TPosition::VECCALC> redBuf_;
    TBuf<TPosition::VECCALC> accMaxBuf_;
    TBuf<TPosition::VECCALC> accSumBuf_;
    TBuf<TPosition::VECCALC> scalarBuf_;

    GlobalTensor<T> inputGMX;
    GlobalTensor<T> outputGMY;

    int64_t totalNum_ = 0;
    int64_t outerSize_ = 0;
    int64_t axisSize_ = 1;
    int64_t innerSize_ = 1;
    int64_t ubFactor_ = 1;
    int64_t workStart_ = 0;
    int64_t workEnd_ = 0;
    bool isBf16_ = false;
};

template <typename T>
__aicore__ inline void Softmax<T>::Init(GM_ADDR x, GM_ADDR y, const SoftmaxTilingData* tilingData)
{
    // totalNum 字段：bit62 为 bf16 标志，低 62 位为真实元素数
    isBf16_ = (tilingData->totalNum & BF16_FLAG) != 0;
    totalNum_ = tilingData->totalNum & TOTAL_NUM_MASK;
    const int64_t blockFactor = Low32(tilingData->blockFactor);
    axisSize_ = High32(tilingData->blockFactor);
    ubFactor_ = Low32(tilingData->ubFactor);
    innerSize_ = High32(tilingData->ubFactor);
    if (ubFactor_ < 1) {
        ubFactor_ = 1;
    }
    outerSize_ = (axisSize_ > 0 && innerSize_ > 0) ? (totalNum_ / (axisSize_ * innerSize_)) : 0;

    // 尾轴按行（outer * inner）切分，非尾轴按 outer 切分
    const int64_t workNum = (innerSize_ == 1) ? (outerSize_ * innerSize_) : outerSize_;
    workStart_ = static_cast<int64_t>(GetBlockIdx()) * blockFactor;
    workEnd_ = workStart_ + blockFactor;
    if (workEnd_ > workNum) {
        workEnd_ = workNum;
    }

    inputGMX.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x), totalNum_);
    outputGMY.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(y), totalNum_);

    pipe.InitBuffer(inputQueueX, BUFFER_NUM, static_cast<uint32_t>(ubFactor_ * static_cast<int64_t>(sizeof(T))));
    pipe.InitBuffer(outputQueueY, BUFFER_NUM, static_cast<uint32_t>(ubFactor_ * static_cast<int64_t>(sizeof(T))));
    pipe.InitBuffer(expBuf_, static_cast<uint32_t>(ubFactor_ * static_cast<int64_t>(sizeof(float))));
    pipe.InitBuffer(redBuf_, static_cast<uint32_t>(ubFactor_ * static_cast<int64_t>(sizeof(float))));
    pipe.InitBuffer(scalarBuf_, SCALAR_BUF_SIZE);
    if (innerSize_ > 1) {
        pipe.InitBuffer(accMaxBuf_, static_cast<uint32_t>(ubFactor_ * static_cast<int64_t>(sizeof(float))));
        pipe.InitBuffer(accSumBuf_, static_cast<uint32_t>(ubFactor_ * static_cast<int64_t>(sizeof(float))));
    }
}

template <typename T>
__aicore__ inline void Softmax<T>::LoadChunk(int64_t gmOffset, int32_t count)
{
    LocalTensor<T> xLocal = inputQueueX.AllocTensor<T>();
    DataCopyExtParams copyParams{1, static_cast<uint32_t>(count * static_cast<int32_t>(sizeof(T))), 0, 0, 0};
    DataCopyPadExtParams<T> padParams{false, 0, 0, 0};
    DataCopyPad(xLocal, inputGMX[gmOffset], copyParams, padParams);
    inputQueueX.EnQue(xLocal);
    xLocal = inputQueueX.DeQue<T>();

    LocalTensor<float> expBuf = expBuf_.Get<float>();
    if constexpr (std::is_same<T, float>::value) {
        Muls(expBuf, xLocal, 1.0f, count);
    } else if (isBf16_) {
        // bf16 与 half 同为 2 字节且共用 MODE_0，按位重解释后转成 float 计算
        LocalTensor<bfloat16_t> xBf16 = xLocal.template ReinterpretCast<bfloat16_t>();
        Cast(expBuf, xBf16, RoundMode::CAST_NONE, count);
    } else {
        Cast(expBuf, xLocal, RoundMode::CAST_NONE, count);
    }
    inputQueueX.FreeTensor(xLocal);
}

template <typename T>
__aicore__ inline float Softmax<T>::ChunkMax(int32_t count)
{
    LocalTensor<float> expBuf = expBuf_.Get<float>();
    LocalTensor<float> redBuf = redBuf_.Get<float>();
    LocalTensor<float> scalarBuf = scalarBuf_.Get<float>();
    ReduceMax<float>(scalarBuf, expBuf, redBuf, count);
    return scalarBuf.GetValue(0);
}

template <typename T>
__aicore__ inline float Softmax<T>::ChunkExpSum(int32_t count, float maxValue)
{
    LocalTensor<float> expBuf = expBuf_.Get<float>();
    LocalTensor<float> redBuf = redBuf_.Get<float>();
    LocalTensor<float> scalarBuf = scalarBuf_.Get<float>();
    Adds(expBuf, expBuf, -maxValue, count);
    Exp(expBuf, expBuf, count);
    ReduceSum<float>(scalarBuf, expBuf, redBuf, count);
    return scalarBuf.GetValue(0);
}

template <typename T>
__aicore__ inline void Softmax<T>::ProcessContiguousRow(int64_t row)
{
    const int64_t base = row * axisSize_;

    float maxValue = 0.0f;
    bool firstChunk = true;
    for (int64_t offset = 0; offset < axisSize_; offset += ubFactor_) {
        const int64_t remain = axisSize_ - offset;
        const int32_t count = static_cast<int32_t>(remain < ubFactor_ ? remain : ubFactor_);
        LoadChunk(base + offset, count);
        const float chunkMax = ChunkMax(count);
        if (firstChunk) {
            maxValue = chunkMax;
            firstChunk = false;
        } else if (chunkMax > maxValue || chunkMax != chunkMax) {
            maxValue = chunkMax;
        }
    }

    float sumValue = 0.0f;
    for (int64_t offset = 0; offset < axisSize_; offset += ubFactor_) {
        const int64_t remain = axisSize_ - offset;
        const int32_t count = static_cast<int32_t>(remain < ubFactor_ ? remain : ubFactor_);
        LoadChunk(base + offset, count);
        sumValue += ChunkExpSum(count, maxValue);
    }
    const float invSum = 1.0f / sumValue;

    for (int64_t offset = 0; offset < axisSize_; offset += ubFactor_) {
        const int64_t remain = axisSize_ - offset;
        const int32_t count = static_cast<int32_t>(remain < ubFactor_ ? remain : ubFactor_);
        LoadChunk(base + offset, count);
        LocalTensor<float> expBuf = expBuf_.Get<float>();
        Adds(expBuf, expBuf, -maxValue, count);
        Exp(expBuf, expBuf, count);

        LocalTensor<T> yLocal = outputQueueY.AllocTensor<T>();
        if constexpr (std::is_same<T, float>::value) {
            Muls(yLocal, expBuf, invSum, count);
        } else {
            Muls(expBuf, expBuf, invSum, count);
            if (isBf16_) {
                // f32 -> bf16 只有 CAST_RINT（就近偶数舍入）可用，与 numpy 的舍入一致
                LocalTensor<bfloat16_t> yBf16 = yLocal.template ReinterpretCast<bfloat16_t>();
                Cast(yBf16, expBuf, RoundMode::CAST_RINT, count);
            } else {
                Cast(yLocal, expBuf, RoundMode::CAST_NONE, count);
            }
        }
        outputQueueY.EnQue(yLocal);
        yLocal = outputQueueY.DeQue<T>();

        DataCopyExtParams copyParams{1, static_cast<uint32_t>(count * static_cast<int32_t>(sizeof(T))), 0, 0, 0};
        DataCopyPad(outputGMY[base + offset], yLocal, copyParams);
        outputQueueY.FreeTensor(yLocal);
    }
}

template <typename T>
__aicore__ inline void Softmax<T>::ProcessStridedOuter(int64_t outerIndex)
{
    const int64_t base = outerIndex * axisSize_ * innerSize_;
    // 每次处理的 inner 元素个数；ubFactor_ 已在 host 侧限制为不超过 innerSize_
    const int64_t jStep = (ubFactor_ > 0) ? ubFactor_ : 1;
    LocalTensor<float> expBuf = expBuf_.Get<float>();
    LocalTensor<float> accMax = accMaxBuf_.Get<float>();
    LocalTensor<float> accSum = accSumBuf_.Get<float>();

    for (int64_t j0 = 0; j0 < innerSize_; j0 += jStep) {
        // 尾块与上一块重叠，保证每块长度都是 jStep，避免出现极短的 DMA
        const int64_t start = (j0 + jStep <= innerSize_) ? j0 : (innerSize_ - jStep);
        const int32_t count = static_cast<int32_t>(jStep);
        const int64_t colBase = base + start;

        // 第一遍：逐行取最大值
        for (int64_t k = 0; k < axisSize_; ++k) {
            LoadChunk(colBase + k * innerSize_, count);
            if (k == 0) {
                Adds(accMax, expBuf, 0.0f, count);
            } else {
                Max(accMax, accMax, expBuf, count);
            }
        }

        // 第二遍：按最大值求 exp 之和
        for (int64_t k = 0; k < axisSize_; ++k) {
            LoadChunk(colBase + k * innerSize_, count);
            Sub(expBuf, expBuf, accMax, count);
            Exp(expBuf, expBuf, count);
            if (k == 0) {
                Adds(accSum, expBuf, 0.0f, count);
            } else {
                Add(accSum, accSum, expBuf, count);
            }
        }

        // 第三遍：归一化并逐行写回结果
        for (int64_t k = 0; k < axisSize_; ++k) {
            LoadChunk(colBase + k * innerSize_, count);
            Sub(expBuf, expBuf, accMax, count);
            Exp(expBuf, expBuf, count);
            Div(expBuf, expBuf, accSum, count);

            LocalTensor<T> yLocal = outputQueueY.AllocTensor<T>();
            if constexpr (std::is_same<T, float>::value) {
                Adds(yLocal, expBuf, 0.0f, count);
            } else if (isBf16_) {
                LocalTensor<bfloat16_t> yBf16 = yLocal.template ReinterpretCast<bfloat16_t>();
                Cast(yBf16, expBuf, RoundMode::CAST_RINT, count);
            } else {
                Cast(yLocal, expBuf, RoundMode::CAST_NONE, count);
            }
            outputQueueY.EnQue(yLocal);
            yLocal = outputQueueY.DeQue<T>();

            DataCopyExtParams copyParams{1, static_cast<uint32_t>(count * static_cast<int32_t>(sizeof(T))), 0, 0, 0};
            DataCopyPad(outputGMY[colBase + k * innerSize_], yLocal, copyParams);
            outputQueueY.FreeTensor(yLocal);
        }
    }
}

template <typename T>
__aicore__ inline void Softmax<T>::Process()
{
    if (axisSize_ <= 0 || workStart_ >= workEnd_) {
        return;
    }
    if (innerSize_ == 1) {
        for (int64_t row = workStart_; row < workEnd_; ++row) {
            ProcessContiguousRow(row);
        }
    } else {
        for (int64_t outerIndex = workStart_; outerIndex < workEnd_; ++outerIndex) {
            ProcessStridedOuter(outerIndex);
        }
    }
}

} // namespace NsSoftmax
#endif // SOFTMAX_H
