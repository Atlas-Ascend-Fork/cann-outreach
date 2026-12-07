/*!
 * \file softmax.h
 * \brief Softmax 算子 kernel 类定义
 *
 * 沿任意维 dim 计算 softmax：y_i = exp(x_i - max) / sum(exp(x_j - max))。
 * 把张量按 dim 展开为 [outer, axis, inner]，逐列（每个 (o, i) 组合）沿 axis 归约。
 *   - inner == 1：归约轴是连续尾部，按“行”分块、三趟（最大值 / 指数和 / 写出）处理。
 *   - inner  > 1：归约轴跨步访存，按列块跨核切分，三趟遍历 axis 行做向量累加。
 */

#ifndef SOFTMAX_H
#define SOFTMAX_H

#include <type_traits>

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "softmax_tiling_data.h"
#include "softmax_tiling_key.h"

namespace NsSoftmax {

using namespace AscendC;

constexpr int32_t BUFFER_NUM = 1;
constexpr uint32_t BLOCK_BYTES = 32U;
constexpr uint32_t REDUCE_PER_REPEAT_FP32 = 64U;
constexpr uint32_t REDUCE_TMP_ALIGN_BLOCKS = 8U;
constexpr uint32_t MIN_REDUCE_TMP_BYTES = 4096U;
constexpr float NEG_INF = -3.402823466e38f;

__aicore__ inline uint32_t AlignUpBytes(uint32_t bytes)
{
    return (bytes + BLOCK_BYTES - 1U) / BLOCK_BYTES * BLOCK_BYTES;
}

__aicore__ inline int64_t MinI64(int64_t a, int64_t b)
{
    return (a < b) ? a : b;
}

template <typename T>
class Softmax {
public:
    __aicore__ inline Softmax(){};

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, const SoftmaxTilingData* tilingData);
    __aicore__ inline void Process();

private:
    __aicore__ inline void ProcessLastDim();
    __aicore__ inline void ProcessStrided();
    __aicore__ inline void LoadRow(int64_t offset, uint32_t num);
    __aicore__ inline void StoreRow(int64_t offset, uint32_t num);

private:
    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueueX;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outputQueueY;
    TBuf<TPosition::VECCALC> workBuf;
    TBuf<TPosition::VECCALC> reduceTmpBuf;
    TBuf<TPosition::VECCALC> maxBuf;
    TBuf<TPosition::VECCALC> sumBuf;

    GlobalTensor<T> inputGMX;
    GlobalTensor<T> outputGMY;

    int64_t outer_ = 1;
    int64_t axis_ = 1;
    int64_t inner_ = 1;
    int64_t tile_ = 1;
};

template <typename T>
__aicore__ inline void Softmax<T>::Init(GM_ADDR x, GM_ADDR y, const SoftmaxTilingData* tilingData)
{
    outer_ = (tilingData->outer > 0) ? tilingData->outer : 1;
    axis_ = (tilingData->axis > 0) ? tilingData->axis : 1;
    inner_ = (tilingData->inner > 0) ? tilingData->inner : 1;
    tile_ = (tilingData->ubFactor > 0) ? tilingData->ubFactor : 1;
    tile_ = MinI64(tile_, axis_ * inner_);

    inputGMX.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x), tilingData->totalNum);
    outputGMY.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(y), tilingData->totalNum);

    uint32_t tileBytesT = static_cast<uint32_t>(tile_) * static_cast<uint32_t>(sizeof(T));
    pipe.InitBuffer(inputQueueX, BUFFER_NUM, AlignUpBytes(tileBytesT));
    pipe.InitBuffer(outputQueueY, BUFFER_NUM, AlignUpBytes(tileBytesT));

    if constexpr (!std::is_same<T, float>::value) {
        pipe.InitBuffer(workBuf, AlignUpBytes(static_cast<uint32_t>(tile_) * static_cast<uint32_t>(sizeof(float))));
    }

    if (inner_ == 1) {
        pipe.InitBuffer(maxBuf, BLOCK_BYTES);
        pipe.InitBuffer(sumBuf, BLOCK_BYTES);
        uint32_t repeats =
            (static_cast<uint32_t>(tile_) + REDUCE_PER_REPEAT_FP32 - 1U) / REDUCE_PER_REPEAT_FP32;
        uint32_t tmpBlocks =
            (repeats + REDUCE_TMP_ALIGN_BLOCKS - 1U) / REDUCE_TMP_ALIGN_BLOCKS * REDUCE_TMP_ALIGN_BLOCKS;
        uint32_t tmpBytes = tmpBlocks * static_cast<uint32_t>(sizeof(float));
        if (tmpBytes < MIN_REDUCE_TMP_BYTES) {
            tmpBytes = MIN_REDUCE_TMP_BYTES;
        }
        pipe.InitBuffer(reduceTmpBuf, tmpBytes);
    } else {
        uint32_t vecBytes = AlignUpBytes(static_cast<uint32_t>(tile_) * static_cast<uint32_t>(sizeof(float)));
        pipe.InitBuffer(maxBuf, vecBytes);
        pipe.InitBuffer(sumBuf, vecBytes);
    }
}

template <typename T>
__aicore__ inline void Softmax<T>::LoadRow(int64_t offset, uint32_t num)
{
    LocalTensor<T> xLocal = inputQueueX.AllocTensor<T>();
    DataCopyExtParams copyParams;
    copyParams.blockCount = 1;
    copyParams.blockLen = num * static_cast<uint32_t>(sizeof(T));
    copyParams.srcStride = 0;
    copyParams.dstStride = 0;
    copyParams.rsv = 0;
    DataCopyPadExtParams<T> padParams{false, 0, 0, 0};
    DataCopyPad(xLocal, inputGMX[offset], copyParams, padParams);
    inputQueueX.EnQue(xLocal);
}

template <typename T>
__aicore__ inline void Softmax<T>::StoreRow(int64_t offset, uint32_t num)
{
    LocalTensor<T> yLocal = outputQueueY.DeQue<T>();
    DataCopyExtParams copyParams;
    copyParams.blockCount = 1;
    copyParams.blockLen = num * static_cast<uint32_t>(sizeof(T));
    copyParams.srcStride = 0;
    copyParams.dstStride = 0;
    copyParams.rsv = 0;
    DataCopyPad(outputGMY[offset], yLocal, copyParams);
    outputQueueY.FreeTensor(yLocal);
}

template <typename T>
__aicore__ inline void Softmax<T>::ProcessLastDim()
{
    int64_t blockNum = static_cast<int64_t>(GetBlockNum());
    int64_t blockIdx = static_cast<int64_t>(GetBlockIdx());
    if (blockNum < 1) {
        blockNum = 1;
    }
    uint32_t chunk = static_cast<uint32_t>(tile_);
    LocalTensor<float> maxScalar = maxBuf.Get<float>();
    LocalTensor<float> sumScalar = sumBuf.Get<float>();
    LocalTensor<float> tmpLocal = reduceTmpBuf.Get<float>();

    for (int64_t row = blockIdx; row < outer_; row += blockNum) {
        int64_t base = row * axis_;
        float rowMax = NEG_INF;
        for (int64_t c0 = 0; c0 < axis_; c0 += static_cast<int64_t>(chunk)) {
            uint32_t num = static_cast<uint32_t>(MinI64(static_cast<int64_t>(chunk), axis_ - c0));
            LoadRow(base + c0, num);
            LocalTensor<T> xLocal = inputQueueX.DeQue<T>();
            LocalTensor<float> xf;
            if constexpr (std::is_same<T, float>::value) {
                xf = xLocal;
            } else {
                xf = workBuf.Get<float>();
                Cast(xf, xLocal, RoundMode::CAST_NONE, static_cast<int32_t>(num));
            }
            ReduceMax<float>(maxScalar, xf, tmpLocal, static_cast<int32_t>(num), false);
            float chunkMax = maxScalar.GetValue(0);
            if (chunkMax > rowMax) {
                rowMax = chunkMax;
            }
            inputQueueX.FreeTensor(xLocal);
        }

        float rowSum = 0.0f;
        for (int64_t c0 = 0; c0 < axis_; c0 += static_cast<int64_t>(chunk)) {
            uint32_t num = static_cast<uint32_t>(MinI64(static_cast<int64_t>(chunk), axis_ - c0));
            LoadRow(base + c0, num);
            LocalTensor<T> xLocal = inputQueueX.DeQue<T>();
            LocalTensor<float> xf;
            if constexpr (std::is_same<T, float>::value) {
                xf = xLocal;
            } else {
                xf = workBuf.Get<float>();
                Cast(xf, xLocal, RoundMode::CAST_NONE, static_cast<int32_t>(num));
            }
            Adds(xf, xf, -rowMax, static_cast<int32_t>(num));
            Exp(xf, xf, static_cast<int32_t>(num));
            ReduceSum<float>(sumScalar, xf, tmpLocal, static_cast<int32_t>(num));
            rowSum += sumScalar.GetValue(0);
            inputQueueX.FreeTensor(xLocal);
        }

        float invSum = (rowSum != 0.0f) ? (1.0f / rowSum) : 0.0f;
        for (int64_t c0 = 0; c0 < axis_; c0 += static_cast<int64_t>(chunk)) {
            uint32_t num = static_cast<uint32_t>(MinI64(static_cast<int64_t>(chunk), axis_ - c0));
            LoadRow(base + c0, num);
            LocalTensor<T> xLocal = inputQueueX.DeQue<T>();
            LocalTensor<T> yLocal = outputQueueY.AllocTensor<T>();
            LocalTensor<float> yf;
            if constexpr (std::is_same<T, float>::value) {
                yf = yLocal;
                Adds(yf, xLocal, 0.0f, static_cast<int32_t>(num));
            } else {
                yf = workBuf.Get<float>();
                Cast(yf, xLocal, RoundMode::CAST_NONE, static_cast<int32_t>(num));
            }
            Adds(yf, yf, -rowMax, static_cast<int32_t>(num));
            Exp(yf, yf, static_cast<int32_t>(num));
            Muls(yf, yf, invSum, static_cast<int32_t>(num));
            if constexpr (!std::is_same<T, float>::value) {
                Cast(yLocal, yf, RoundMode::CAST_RINT, static_cast<int32_t>(num));
            }
            inputQueueX.FreeTensor(xLocal);
            outputQueueY.EnQue(yLocal);
            StoreRow(base + c0, num);
        }
    }
}

template <typename T>
__aicore__ inline void Softmax<T>::ProcessStrided()
{
    int64_t blockNum = static_cast<int64_t>(GetBlockNum());
    int64_t blockIdx = static_cast<int64_t>(GetBlockIdx());
    if (blockNum < 1) {
        blockNum = 1;
    }
    int64_t innerTile = tile_;
    int64_t tilesPerOuter = (inner_ + innerTile - 1) / innerTile;
    int64_t totalTasks = outer_ * tilesPerOuter;
    LocalTensor<float> maxVec = maxBuf.Get<float>();
    LocalTensor<float> sumVec = sumBuf.Get<float>();

    for (int64_t task = blockIdx; task < totalTasks; task += blockNum) {
        int64_t o = task / tilesPerOuter;
        int64_t t = task - o * tilesPerOuter;
        int64_t i0 = t * innerTile;
        uint32_t num = static_cast<uint32_t>(MinI64(innerTile, inner_ - i0));
        int64_t base = o * axis_ * inner_ + i0;
        int32_t count = static_cast<int32_t>(num);

        Duplicate(maxVec, NEG_INF, count);
        for (int64_t a = 0; a < axis_; ++a) {
            int64_t offset = base + a * inner_;
            LoadRow(offset, num);
            LocalTensor<T> xLocal = inputQueueX.DeQue<T>();
            LocalTensor<float> xf;
            if constexpr (std::is_same<T, float>::value) {
                xf = xLocal;
            } else {
                xf = workBuf.Get<float>();
                Cast(xf, xLocal, RoundMode::CAST_NONE, count);
            }
            Max(maxVec, maxVec, xf, count);
            inputQueueX.FreeTensor(xLocal);
        }

        Duplicate(sumVec, 0.0f, count);
        for (int64_t a = 0; a < axis_; ++a) {
            int64_t offset = base + a * inner_;
            LoadRow(offset, num);
            LocalTensor<T> xLocal = inputQueueX.DeQue<T>();
            LocalTensor<float> xf;
            if constexpr (std::is_same<T, float>::value) {
                xf = xLocal;
            } else {
                xf = workBuf.Get<float>();
                Cast(xf, xLocal, RoundMode::CAST_NONE, count);
            }
            Sub(xf, xf, maxVec, count);
            Exp(xf, xf, count);
            Add(sumVec, sumVec, xf, count);
            inputQueueX.FreeTensor(xLocal);
        }

        for (int64_t a = 0; a < axis_; ++a) {
            int64_t offset = base + a * inner_;
            LoadRow(offset, num);
            LocalTensor<T> xLocal = inputQueueX.DeQue<T>();
            LocalTensor<T> yLocal = outputQueueY.AllocTensor<T>();
            LocalTensor<float> yf;
            if constexpr (std::is_same<T, float>::value) {
                yf = yLocal;
                Adds(yf, xLocal, 0.0f, count);
            } else {
                yf = workBuf.Get<float>();
                Cast(yf, xLocal, RoundMode::CAST_NONE, count);
            }
            Sub(yf, yf, maxVec, count);
            Exp(yf, yf, count);
            Div(yf, yf, sumVec, count);
            if constexpr (!std::is_same<T, float>::value) {
                Cast(yLocal, yf, RoundMode::CAST_RINT, count);
            }
            inputQueueX.FreeTensor(xLocal);
            outputQueueY.EnQue(yLocal);
            StoreRow(offset, num);
        }
    }
}

template <typename T>
__aicore__ inline void Softmax<T>::Process()
{
    if (inner_ == 1) {
        ProcessLastDim();
    } else {
        ProcessStrided();
    }
}

} // namespace NsSoftmax
#endif // SOFTMAX_H
