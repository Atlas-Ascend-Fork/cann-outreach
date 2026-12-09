/*!
 * \file softmax.h
 * \brief Softmax 算子 kernel 类定义
 *
 * 支持沿任意轴（attr dim）的 softmax，计算时把张量视作 [outer, reduceLen, inner]：
 *  - dim 为最后一维时（inner == 1）：整行搬入 UB，用向量规约求每行最大值与和；
 *  - dim 不在最后一维时（inner > 1）：沿 inner 方向分块，对每块沿 reduce 轴
 *    做 max / sum / 归一化三趟扫描，全程在 UB 上用向量指令完成。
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
constexpr uint32_t UB_ALIGN_BYTES = 32;

template <typename U>
struct SoftmaxIsFloat {
    static constexpr bool value = false;
};
template <>
struct SoftmaxIsFloat<float> {
    static constexpr bool value = true;
};

template <typename U>
struct SoftmaxIsBf16 {
    static constexpr bool value = false;
};
template <>
struct SoftmaxIsBf16<bfloat16_t> {
    static constexpr bool value = true;
};

__aicore__ inline uint32_t SoftmaxAlignUp(int64_t bytes)
{
    return static_cast<uint32_t>((bytes + UB_ALIGN_BYTES - 1) / UB_ALIGN_BYTES * UB_ALIGN_BYTES);
}

template <typename T>
class Softmax {
public:
    __aicore__ inline Softmax(){};

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, const SoftmaxTilingData* tilingData);
    __aicore__ inline void Process();

private:
    // 最后一维 softmax（inner == 1）：一行一次向量规约
    __aicore__ inline void ProcessRows();
    __aicore__ inline void CopyIn(int64_t rowIdx);
    __aicore__ inline void Compute();
    __aicore__ inline void CopyOut(int64_t rowIdx);
    __aicore__ inline void SyncVectorToScalar();
    __aicore__ inline void SyncScalarToVector();

    // 非最后一维 softmax（inner > 1）：沿 reduce 轴三趟扫描
    __aicore__ inline void ProcessTiles();
    __aicore__ inline void LoadChunk(int64_t gmOffset, int32_t len, const LocalTensor<T>& xLocal);
    __aicore__ inline void StoreChunk(int64_t gmOffset, int32_t len);
    __aicore__ inline LocalTensor<float> ToFloat(const LocalTensor<T>& src, int32_t len);
    __aicore__ inline void TileMaxPass(int64_t gmBase, int32_t len);
    __aicore__ inline void TileSumPass(int64_t gmBase, int32_t len);
    __aicore__ inline void TileOutPass(int64_t gmBase, int32_t len);

private:
    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueueX;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outputQueueY;
    TBuf<TPosition::VECCALC> fp32Buf;
    TBuf<TPosition::VECCALC> reduceBuf;
    TBuf<TPosition::VECCALC> statBuf;
    TBuf<TPosition::VECCALC> accMaxBuf;
    TBuf<TPosition::VECCALC> accSumBuf;

    GlobalTensor<T> inputGMX;
    GlobalTensor<T> outputGMY;

    int64_t outer_ = 1;
    int64_t reduceLen_ = 1;
    int64_t inner_ = 1;
    int64_t tileLen_ = 0;
    int64_t numTiles_ = 0;
};

template <typename T>
__aicore__ inline void Softmax<T>::Init(GM_ADDR x, GM_ADDR y, const SoftmaxTilingData* tilingData)
{
    outer_ = tilingData->outer;
    reduceLen_ = tilingData->reduceLen;
    inner_ = tilingData->inner;
    tileLen_ = tilingData->tileLen;
    numTiles_ = tilingData->numTiles;

    inputGMX.SetGlobalBuffer((__gm__ T*)x);
    outputGMY.SetGlobalBuffer((__gm__ T*)y);

    if (inner_ == 1) {
        uint32_t rowBytes = SoftmaxAlignUp(reduceLen_ * static_cast<int64_t>(sizeof(T)));
        uint32_t fp32Bytes = SoftmaxAlignUp(reduceLen_ * static_cast<int64_t>(sizeof(float)));
        // ReduceMax/ReduceSum 所需的临时空间，按每 16 个元素 1 个 float 预留并留余量
        uint32_t workBytes = SoftmaxAlignUp((reduceLen_ / 16 + 8) * static_cast<int64_t>(sizeof(float)));
        pipe.InitBuffer(inputQueueX, BUFFER_NUM, rowBytes);
        pipe.InitBuffer(outputQueueY, BUFFER_NUM, rowBytes);
        if constexpr (!SoftmaxIsFloat<T>::value) {
            pipe.InitBuffer(fp32Buf, fp32Bytes);
        }
        pipe.InitBuffer(reduceBuf, workBytes);
        pipe.InitBuffer(statBuf, 256);
    } else {
        uint32_t tileBytes = SoftmaxAlignUp(tileLen_ * static_cast<int64_t>(sizeof(T)));
        uint32_t fp32Bytes = SoftmaxAlignUp(tileLen_ * static_cast<int64_t>(sizeof(float)));
        pipe.InitBuffer(inputQueueX, BUFFER_NUM, tileBytes);
        pipe.InitBuffer(outputQueueY, BUFFER_NUM, tileBytes);
        if constexpr (!SoftmaxIsFloat<T>::value) {
            pipe.InitBuffer(fp32Buf, fp32Bytes);
        }
        pipe.InitBuffer(accMaxBuf, fp32Bytes);
        pipe.InitBuffer(accSumBuf, fp32Bytes);
    }
}

template <typename T>
__aicore__ inline void Softmax<T>::SyncVectorToScalar()
{
    event_t eventId = static_cast<event_t>(pipe.FetchEventID(HardEvent::V_S));
    SetFlag<HardEvent::V_S>(eventId);
    WaitFlag<HardEvent::V_S>(eventId);
}

template <typename T>
__aicore__ inline void Softmax<T>::SyncScalarToVector()
{
    event_t eventId = static_cast<event_t>(pipe.FetchEventID(HardEvent::S_V));
    SetFlag<HardEvent::S_V>(eventId);
    WaitFlag<HardEvent::S_V>(eventId);
}

template <typename T>
__aicore__ inline void Softmax<T>::LoadChunk(int64_t gmOffset, int32_t len, const LocalTensor<T>& xLocal)
{
    DataCopyExtParams copyParams;
    copyParams.blockCount = 1;
    copyParams.blockLen = static_cast<uint32_t>(static_cast<int64_t>(len) * static_cast<int64_t>(sizeof(T)));
    copyParams.srcStride = 0;
    copyParams.dstStride = 0;
    DataCopyPadExtParams<T> padParams;
    DataCopyPad(xLocal, inputGMX[gmOffset], copyParams, padParams);
}

template <typename T>
__aicore__ inline void Softmax<T>::StoreChunk(int64_t gmOffset, int32_t len)
{
    LocalTensor<T> yLocal = outputQueueY.DeQue<T>();
    DataCopyExtParams copyParams;
    copyParams.blockCount = 1;
    copyParams.blockLen = static_cast<uint32_t>(static_cast<int64_t>(len) * static_cast<int64_t>(sizeof(T)));
    copyParams.srcStride = 0;
    copyParams.dstStride = 0;
    DataCopyPad(outputGMY[gmOffset], yLocal, copyParams);
    outputQueueY.FreeTensor(yLocal);
}

template <typename T>
__aicore__ inline void Softmax<T>::CopyIn(int64_t rowIdx)
{
    LocalTensor<T> xLocal = inputQueueX.AllocTensor<T>();
    LoadChunk(rowIdx * reduceLen_, static_cast<int32_t>(reduceLen_), xLocal);
    inputQueueX.EnQue(xLocal);
}

template <typename T>
__aicore__ inline void Softmax<T>::CopyOut(int64_t rowIdx)
{
    StoreChunk(rowIdx * reduceLen_, static_cast<int32_t>(reduceLen_));
}

template <typename T>
__aicore__ inline void Softmax<T>::Compute()
{
    const int32_t count = static_cast<int32_t>(reduceLen_);
    LocalTensor<T> xLocal = inputQueueX.DeQue<T>();
    LocalTensor<float> fLocal;
    if constexpr (SoftmaxIsFloat<T>::value) {
        fLocal = xLocal;
    } else {
        fLocal = fp32Buf.Get<float>();
        Cast(fLocal, xLocal, RoundMode::CAST_NONE, count);
        PipeBarrier<PIPE_V>();
    }

    LocalTensor<float> workLocal = reduceBuf.Get<float>();
    LocalTensor<float> statLocal = statBuf.Get<float>();

    // 1. 行内最大值，并搬到标量
    ReduceMax<float>(statLocal, fLocal, workLocal, count);
    SyncVectorToScalar();
    float maxValue = statLocal.GetValue(0);
    SyncScalarToVector();

    // 2. exp(x - max)
    Adds(fLocal, fLocal, -maxValue, count);
    PipeBarrier<PIPE_V>();
    Exp(fLocal, fLocal, count);
    PipeBarrier<PIPE_V>();

    // 3. 行内求和，并计算归一化系数
    ReduceSum<float>(statLocal, fLocal, workLocal, count);
    SyncVectorToScalar();
    float sumValue = statLocal.GetValue(0);
    SyncScalarToVector();
    float invSum = (sumValue != 0.0f) ? (1.0f / sumValue) : 0.0f;

    Muls(fLocal, fLocal, invSum, count);
    PipeBarrier<PIPE_V>();

    // 4. 转回输入 dtype 并写出
    LocalTensor<T> yLocal = outputQueueY.AllocTensor<T>();
    if constexpr (SoftmaxIsFloat<T>::value) {
        Adds(yLocal, fLocal, 0.0f, count);
    } else if constexpr (SoftmaxIsBf16<T>::value) {
        Cast(yLocal, fLocal, RoundMode::CAST_RINT, count);
    } else {
        Cast(yLocal, fLocal, RoundMode::CAST_NONE, count);
    }
    PipeBarrier<PIPE_V>();

    inputQueueX.FreeTensor(xLocal);
    outputQueueY.EnQue(yLocal);
}

template <typename T>
__aicore__ inline void Softmax<T>::ProcessRows()
{
    int64_t blockIdx = static_cast<int64_t>(GetBlockIdx());
    int64_t blockNum = static_cast<int64_t>(GetBlockNum());
    if (blockNum <= 0) {
        blockNum = 1;
    }
    if (blockIdx >= blockNum) {
        return;
    }
    int64_t baseRows = outer_ / blockNum;
    int64_t extraRows = outer_ % blockNum;
    int64_t rowsThisCore = baseRows + (blockIdx < extraRows ? 1 : 0);
    int64_t rowStart = blockIdx * baseRows + (blockIdx < extraRows ? blockIdx : extraRows);

    for (int64_t i = 0; i < rowsThisCore; ++i) {
        CopyIn(rowStart + i);
        Compute();
        CopyOut(rowStart + i);
    }
}

template <typename T>
__aicore__ inline LocalTensor<float> Softmax<T>::ToFloat(const LocalTensor<T>& src, int32_t len)
{
    if constexpr (SoftmaxIsFloat<T>::value) {
        return src;
    } else {
        LocalTensor<float> fLocal = fp32Buf.Get<float>();
        Cast(fLocal, src, RoundMode::CAST_NONE, len);
        return fLocal;
    }
}

template <typename T>
__aicore__ inline void Softmax<T>::TileMaxPass(int64_t gmBase, int32_t len)
{
    LocalTensor<float> accMax = accMaxBuf.Get<float>();
    for (int64_t r = 0; r < reduceLen_; ++r) {
        LocalTensor<T> xLocal = inputQueueX.AllocTensor<T>();
        LoadChunk(gmBase + r * inner_, len, xLocal);
        inputQueueX.EnQue(xLocal);
        xLocal = inputQueueX.DeQue<T>();
        LocalTensor<float> fLocal = ToFloat(xLocal, len);
        if (r == 0) {
            // 首块直接作为初值，保证全 -inf 切片的语义与参考实现一致
            Adds(accMax, fLocal, 0.0f, len);
        } else {
            Max(accMax, accMax, fLocal, len);
        }
        PipeBarrier<PIPE_V>();
        inputQueueX.FreeTensor(xLocal);
    }
}

template <typename T>
__aicore__ inline void Softmax<T>::TileSumPass(int64_t gmBase, int32_t len)
{
    LocalTensor<float> accMax = accMaxBuf.Get<float>();
    LocalTensor<float> accSum = accSumBuf.Get<float>();
    Duplicate(accSum, 0.0f, len);
    PipeBarrier<PIPE_V>();
    for (int64_t r = 0; r < reduceLen_; ++r) {
        LocalTensor<T> xLocal = inputQueueX.AllocTensor<T>();
        LoadChunk(gmBase + r * inner_, len, xLocal);
        inputQueueX.EnQue(xLocal);
        xLocal = inputQueueX.DeQue<T>();
        LocalTensor<float> fLocal = ToFloat(xLocal, len);
        Sub(fLocal, fLocal, accMax, len);
        PipeBarrier<PIPE_V>();
        Exp(fLocal, fLocal, len);
        PipeBarrier<PIPE_V>();
        Add(accSum, accSum, fLocal, len);
        PipeBarrier<PIPE_V>();
        inputQueueX.FreeTensor(xLocal);
    }
}

template <typename T>
__aicore__ inline void Softmax<T>::TileOutPass(int64_t gmBase, int32_t len)
{
    LocalTensor<float> accMax = accMaxBuf.Get<float>();
    LocalTensor<float> accSum = accSumBuf.Get<float>();
    for (int64_t r = 0; r < reduceLen_; ++r) {
        int64_t gmOffset = gmBase + r * inner_;
        LocalTensor<T> xLocal = inputQueueX.AllocTensor<T>();
        LoadChunk(gmOffset, len, xLocal);
        inputQueueX.EnQue(xLocal);
        xLocal = inputQueueX.DeQue<T>();
        LocalTensor<float> fLocal = ToFloat(xLocal, len);
        Sub(fLocal, fLocal, accMax, len);
        PipeBarrier<PIPE_V>();
        Exp(fLocal, fLocal, len);
        PipeBarrier<PIPE_V>();
        Div(fLocal, fLocal, accSum, len);
        PipeBarrier<PIPE_V>();

        LocalTensor<T> yLocal = outputQueueY.AllocTensor<T>();
        if constexpr (SoftmaxIsFloat<T>::value) {
            Adds(yLocal, fLocal, 0.0f, len);
        } else if constexpr (SoftmaxIsBf16<T>::value) {
            Cast(yLocal, fLocal, RoundMode::CAST_RINT, len);
        } else {
            Cast(yLocal, fLocal, RoundMode::CAST_NONE, len);
        }
        PipeBarrier<PIPE_V>();
        inputQueueX.FreeTensor(xLocal);
        outputQueueY.EnQue(yLocal);
        StoreChunk(gmOffset, len);
    }
}

template <typename T>
__aicore__ inline void Softmax<T>::ProcessTiles()
{
    int64_t tasks = outer_ * numTiles_;
    int64_t blockIdx = static_cast<int64_t>(GetBlockIdx());
    int64_t blockNum = static_cast<int64_t>(GetBlockNum());
    if (blockNum <= 0) {
        blockNum = 1;
    }
    if (blockIdx >= blockNum) {
        return;
    }
    int64_t baseTasks = tasks / blockNum;
    int64_t extraTasks = tasks % blockNum;
    int64_t myTasks = baseTasks + (blockIdx < extraTasks ? 1 : 0);
    int64_t taskStart = blockIdx * baseTasks + (blockIdx < extraTasks ? blockIdx : extraTasks);

    for (int64_t t = taskStart; t < taskStart + myTasks; ++t) {
        int64_t outerIdx = t / numTiles_;
        int64_t innerOffset = (t % numTiles_) * tileLen_;
        int64_t len = inner_ - innerOffset;
        if (len > tileLen_) {
            len = tileLen_;
        }
        int64_t gmBase = (outerIdx * reduceLen_) * inner_ + innerOffset;
        TileMaxPass(gmBase, static_cast<int32_t>(len));
        TileSumPass(gmBase, static_cast<int32_t>(len));
        TileOutPass(gmBase, static_cast<int32_t>(len));
    }
}

template <typename T>
__aicore__ inline void Softmax<T>::Process()
{
    if (outer_ <= 0 || reduceLen_ <= 0 || inner_ <= 0) {
        return;
    }
    if (inner_ == 1) {
        ProcessRows();
    } else {
        ProcessTiles();
    }
}

} // namespace NsSoftmax
#endif // SOFTMAX_H
