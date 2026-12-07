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

namespace NsSoftmax {

using namespace AscendC;

constexpr int32_t BUFFER_NUM = 1;
constexpr float NEG_MAX_FLOAT = -3.402823466e+38f;
constexpr uint32_t BLOCK_BYTES = 32U;

template <typename T>
class Softmax {
public:
    __aicore__ inline Softmax(){};

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, const SoftmaxTilingData* tilingData);
    __aicore__ inline void Process();

private:
    __aicore__ inline void CopyIn(int64_t gmOffset, int64_t currentNum);
    __aicore__ inline void CopyOut(int64_t gmOffset, int64_t currentNum);
    __aicore__ inline void CastToFloat(const LocalTensor<float>& dst, const LocalTensor<T>& src, int64_t currentNum);
    __aicore__ inline float GetReduceValue(const LocalTensor<float>& src);
    __aicore__ inline void ProcessLastDim();
    __aicore__ inline void ProcessRow(int64_t row);
    __aicore__ inline void ProcessGeneral();
    __aicore__ inline void ProcessColumnTask(int64_t task);

private:
    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueueX;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outputQueueY;
    TBuf<QuePosition::VECCALC> floatBuf;
    TBuf<QuePosition::VECCALC> workBuf;
    TBuf<QuePosition::VECCALC> reduceBuf;
    TBuf<QuePosition::VECCALC> maxBuf;
    TBuf<QuePosition::VECCALC> sumBuf;

    GlobalTensor<T> inputGMX;
    GlobalTensor<T> outputGMY;

    int64_t totalNum_ = 0;
    int64_t blockFactor_ = 1;
    int64_t ubFactor_ = 1;
    int64_t rowNum_ = 0;    // outer：dim 之前所有维度的乘积
    int64_t rowLen_ = 0;    // axis：dim 维大小
    int64_t inner_ = 1;     // dim 之后所有维度的乘积
    int64_t innerBlock_ = 1;
    int64_t taskNum_ = 0;
};

template <typename T>
__aicore__ inline void Softmax<T>::Init(GM_ADDR x, GM_ADDR y, const SoftmaxTilingData* tilingData)
{
    totalNum_ = tilingData->totalNum;
    blockFactor_ = tilingData->blockFactor;
    ubFactor_ = tilingData->ubFactor;
    rowNum_ = tilingData->rowNum;
    rowLen_ = tilingData->rowLen;
    inner_ = tilingData->inner;
    innerBlock_ = tilingData->innerBlock;
    taskNum_ = tilingData->taskNum;

    if (inner_ > 1) {
        // 跨步列路径：需要 max/sum 两个常驻向量
        int64_t blockNum = innerBlock_ > 0 ? innerBlock_ : 1;
        uint32_t typeBytes = static_cast<uint32_t>(
            (blockNum * static_cast<int64_t>(sizeof(T)) + BLOCK_BYTES - 1) / BLOCK_BYTES * BLOCK_BYTES);
        uint32_t calcBytes = static_cast<uint32_t>(
            (blockNum * static_cast<int64_t>(sizeof(float)) + BLOCK_BYTES - 1) / BLOCK_BYTES * BLOCK_BYTES);
        pipe.InitBuffer(inputQueueX, BUFFER_NUM, typeBytes);
        pipe.InitBuffer(outputQueueY, BUFFER_NUM, typeBytes);
        pipe.InitBuffer(floatBuf, calcBytes);
        pipe.InitBuffer(maxBuf, calcBytes);
        pipe.InitBuffer(sumBuf, calcBytes);
    } else {
        int64_t blockNum = ubFactor_ > 0 ? ubFactor_ : 1;
        uint32_t typeBytes = static_cast<uint32_t>(
            (blockNum * static_cast<int64_t>(sizeof(T)) + BLOCK_BYTES - 1) / BLOCK_BYTES * BLOCK_BYTES);
        uint32_t calcBytes = static_cast<uint32_t>(
            (blockNum * static_cast<int64_t>(sizeof(float)) + BLOCK_BYTES - 1) / BLOCK_BYTES * BLOCK_BYTES);
        pipe.InitBuffer(inputQueueX, BUFFER_NUM, typeBytes);
        pipe.InitBuffer(outputQueueY, BUFFER_NUM, typeBytes);
        pipe.InitBuffer(floatBuf, calcBytes);
        pipe.InitBuffer(workBuf, calcBytes);
        pipe.InitBuffer(reduceBuf, BLOCK_BYTES);
    }

    inputGMX.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x));
    outputGMY.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(y));
}

template <typename T>
__aicore__ inline void Softmax<T>::CopyIn(int64_t gmOffset, int64_t currentNum)
{
    LocalTensor<T> xLocal = inputQueueX.AllocTensor<T>();
    DataCopyExtParams copyParams = {
        1, static_cast<uint32_t>(currentNum * static_cast<int64_t>(sizeof(T))), 0, 0, 0};
    DataCopyPadExtParams<T> padParams;
    DataCopyPad(xLocal, inputGMX[gmOffset], copyParams, padParams);
    inputQueueX.EnQue(xLocal);
}

template <typename T>
__aicore__ inline void Softmax<T>::CopyOut(int64_t gmOffset, int64_t currentNum)
{
    DataCopyExtParams copyParams = {
        1, static_cast<uint32_t>(currentNum * static_cast<int64_t>(sizeof(T))), 0, 0, 0};
    LocalTensor<T> yLocal = outputQueueY.DeQue<T>();
    DataCopyPad(outputGMY[gmOffset], yLocal, copyParams);
    outputQueueY.FreeTensor(yLocal);
}

template <typename T>
__aicore__ inline void Softmax<T>::CastToFloat(
    const LocalTensor<float>& dst, const LocalTensor<T>& src, int64_t currentNum)
{
    if constexpr (IsSameType<T, float>::value) {
        Adds(dst, src, 0.0f, static_cast<int32_t>(currentNum));
    } else {
        Cast(dst, src, RoundMode::CAST_NONE, static_cast<int32_t>(currentNum));
    }
}

template <typename T>
__aicore__ inline float Softmax<T>::GetReduceValue(const LocalTensor<float>& src)
{
    event_t eventId = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_S));
    SetFlag<HardEvent::V_S>(eventId);
    WaitFlag<HardEvent::V_S>(eventId);
    float value = src.GetValue(0);
    // 标量读取完成后才允许后续向量指令复写该 UB 缓冲
    event_t eventIdS = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::S_V));
    SetFlag<HardEvent::S_V>(eventIdS);
    WaitFlag<HardEvent::S_V>(eventIdS);
    return value;
}

template <typename T>
__aicore__ inline void Softmax<T>::ProcessRow(int64_t row)
{
    LocalTensor<float> xf = floatBuf.Get<float>();
    LocalTensor<float> work = workBuf.Get<float>();
    LocalTensor<float> red = reduceBuf.Get<float>();
    const int64_t rowOffset = row * rowLen_;

    // 第一遍：求每行的最大值
    float rowMax = NEG_MAX_FLOAT;
    for (int64_t offset = 0; offset < rowLen_; offset += ubFactor_) {
        int64_t currentNum = rowLen_ - offset;
        if (currentNum > ubFactor_) {
            currentNum = ubFactor_;
        }
        CopyIn(rowOffset + offset, currentNum);
        LocalTensor<T> xLocal = inputQueueX.DeQue<T>();
        CastToFloat(xf, xLocal, currentNum);
        inputQueueX.FreeTensor(xLocal);
        PipeBarrier<PIPE_V>();
        ReduceMax<float>(red, xf, work, static_cast<int32_t>(currentNum), false);
        PipeBarrier<PIPE_V>();
        float chunkMax = GetReduceValue(red);
        if (chunkMax > rowMax) {
            rowMax = chunkMax;
        }
    }

    // 第二遍：求每行 exp(x - max) 的和
    float rowSum = 0.0f;
    for (int64_t offset = 0; offset < rowLen_; offset += ubFactor_) {
        int64_t currentNum = rowLen_ - offset;
        if (currentNum > ubFactor_) {
            currentNum = ubFactor_;
        }
        CopyIn(rowOffset + offset, currentNum);
        LocalTensor<T> xLocal = inputQueueX.DeQue<T>();
        CastToFloat(xf, xLocal, currentNum);
        inputQueueX.FreeTensor(xLocal);
        PipeBarrier<PIPE_V>();
        Adds(xf, xf, -rowMax, static_cast<int32_t>(currentNum));
        PipeBarrier<PIPE_V>();
        Exp(xf, xf, static_cast<int32_t>(currentNum));
        PipeBarrier<PIPE_V>();
        ReduceSum<float>(red, xf, work, static_cast<int32_t>(currentNum));
        PipeBarrier<PIPE_V>();
        rowSum += GetReduceValue(red);
    }

    // 第三遍：归一化并写回
    const float invSum = 1.0f / rowSum;
    for (int64_t offset = 0; offset < rowLen_; offset += ubFactor_) {
        int64_t currentNum = rowLen_ - offset;
        if (currentNum > ubFactor_) {
            currentNum = ubFactor_;
        }
        CopyIn(rowOffset + offset, currentNum);
        LocalTensor<T> xLocal = inputQueueX.DeQue<T>();
        LocalTensor<T> yLocal = outputQueueY.AllocTensor<T>();
        CastToFloat(xf, xLocal, currentNum);
        inputQueueX.FreeTensor(xLocal);
        PipeBarrier<PIPE_V>();
        Adds(xf, xf, -rowMax, static_cast<int32_t>(currentNum));
        PipeBarrier<PIPE_V>();
        Exp(xf, xf, static_cast<int32_t>(currentNum));
        PipeBarrier<PIPE_V>();
        if constexpr (IsSameType<T, float>::value) {
            Muls(yLocal, xf, invSum, static_cast<int32_t>(currentNum));
        } else {
            Muls(xf, xf, invSum, static_cast<int32_t>(currentNum));
            PipeBarrier<PIPE_V>();
            Cast(yLocal, xf, RoundMode::CAST_ROUND, static_cast<int32_t>(currentNum));
        }
        outputQueueY.EnQue(yLocal);
        CopyOut(rowOffset + offset, currentNum);
    }
}

template <typename T>
__aicore__ inline void Softmax<T>::ProcessLastDim()
{
    int64_t startRow = static_cast<int64_t>(GetBlockIdx()) * blockFactor_;
    int64_t endRow = startRow + blockFactor_;
    if (endRow > rowNum_) {
        endRow = rowNum_;
    }
    for (int64_t row = startRow; row < endRow; ++row) {
        ProcessRow(row);
    }
}

template <typename T>
__aicore__ inline void Softmax<T>::ProcessColumnTask(int64_t task)
{
    const int64_t innerBlocks = (inner_ + innerBlock_ - 1) / innerBlock_;
    int64_t outerIdx = task / innerBlocks;
    int64_t innerIdx = task - outerIdx * innerBlocks;
    int64_t i0 = innerIdx * innerBlock_;
    int64_t currentNum = inner_ - i0;
    if (currentNum > innerBlock_) {
        currentNum = innerBlock_;
    }
    const int32_t num = static_cast<int32_t>(currentNum);
    const int64_t base = (outerIdx * rowLen_) * inner_ + i0;

    LocalTensor<float> xf = floatBuf.Get<float>();
    LocalTensor<float> maxLocal = maxBuf.Get<float>();
    LocalTensor<float> sumLocal = sumBuf.Get<float>();

    // 第一遍：按 inner 列求 axis 方向最大值
    Duplicate(maxLocal, NEG_MAX_FLOAT, num);
    PipeBarrier<PIPE_V>();
    for (int64_t a = 0; a < rowLen_; ++a) {
        CopyIn(base + a * inner_, currentNum);
        LocalTensor<T> xLocal = inputQueueX.DeQue<T>();
        CastToFloat(xf, xLocal, currentNum);
        inputQueueX.FreeTensor(xLocal);
        PipeBarrier<PIPE_V>();
        Max(maxLocal, maxLocal, xf, num);
        PipeBarrier<PIPE_V>();
    }

    // 第二遍：求 exp(x - max) 的和
    Duplicate(sumLocal, 0.0f, num);
    PipeBarrier<PIPE_V>();
    for (int64_t a = 0; a < rowLen_; ++a) {
        CopyIn(base + a * inner_, currentNum);
        LocalTensor<T> xLocal = inputQueueX.DeQue<T>();
        CastToFloat(xf, xLocal, currentNum);
        inputQueueX.FreeTensor(xLocal);
        PipeBarrier<PIPE_V>();
        Sub(xf, xf, maxLocal, num);
        PipeBarrier<PIPE_V>();
        Exp(xf, xf, num);
        PipeBarrier<PIPE_V>();
        Add(sumLocal, sumLocal, xf, num);
        PipeBarrier<PIPE_V>();
    }

    // 第三遍：归一化并写回
    for (int64_t a = 0; a < rowLen_; ++a) {
        CopyIn(base + a * inner_, currentNum);
        LocalTensor<T> xLocal = inputQueueX.DeQue<T>();
        LocalTensor<T> yLocal = outputQueueY.AllocTensor<T>();
        CastToFloat(xf, xLocal, currentNum);
        inputQueueX.FreeTensor(xLocal);
        PipeBarrier<PIPE_V>();
        Sub(xf, xf, maxLocal, num);
        PipeBarrier<PIPE_V>();
        Exp(xf, xf, num);
        PipeBarrier<PIPE_V>();
        if constexpr (IsSameType<T, float>::value) {
            Div(yLocal, xf, sumLocal, num);
        } else {
            Div(xf, xf, sumLocal, num);
            PipeBarrier<PIPE_V>();
            Cast(yLocal, xf, RoundMode::CAST_ROUND, num);
        }
        outputQueueY.EnQue(yLocal);
        CopyOut(base + a * inner_, currentNum);
    }
}

template <typename T>
__aicore__ inline void Softmax<T>::ProcessGeneral()
{
    int64_t startTask = static_cast<int64_t>(GetBlockIdx()) * blockFactor_;
    if (startTask >= taskNum_) {
        return;
    }
    int64_t endTask = startTask + blockFactor_;
    if (endTask > taskNum_) {
        endTask = taskNum_;
    }
    for (int64_t task = startTask; task < endTask; ++task) {
        ProcessColumnTask(task);
    }
}

template <typename T>
__aicore__ inline void Softmax<T>::Process()
{
    if (totalNum_ <= 0) {
        return;
    }
    if (inner_ > 1) {
        ProcessGeneral();
    } else {
        ProcessLastDim();
    }
}

} // namespace NsSoftmax
#endif // SOFTMAX_H