/*!
 * \file softmax.h
 * \brief Softmax 算子 kernel 类定义
 *
 * 输入视为 [outer, reduceLen, inner] 三维视图，沿中间轴 reduceLen 做 softmax。
 *   - inner == 1：每个 group 是 GM 中一段连续的行，走行路径（逐行 level-2 reduce）；
 *   - inner >  1：每个 group 是一列，走列分块路径（按 64 列分块，沿 reduceLen 分块流式，
 *                三趟：max -> sum -> normalize）。列内用 fold 归约 + 广播向量运算。
 * 所有计算在 fp32 中完成；half/bf16 输入先宽化、输出用 CAST_RINT 还原。
 * 数值稳定：先减最大值再 exp；求和取倒数即为归一化，非有限值（NaN/Inf）语义自然与 torch 一致。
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

__aicore__ inline int64_t CeilDivI(int64_t a, int64_t b)
{
    return (a + b - 1) / b;
}

__aicore__ inline int64_t AlignUpI(int64_t x, int64_t a)
{
    return (x + a - 1) / a * a;
}

// -inf 的 IEEE754 位模式（避免依赖 INFINITY 宏在 device 端可用性）
__aicore__ inline float NegInfF()
{
    union {
        uint32_t u;
        float f;
    } v;
    v.u = 0xFF800000U;
    return v.f;
}

// 低 wf 位为 1 的掩码（wf <= 64），用于 fp32 向量按 wf 个 lane 处理
__aicore__ inline uint64_t LaneMask(int64_t wf)
{
    return wf >= 64 ? ~0ULL : ((1ULL << wf) - 1ULL);
}

template <typename T>
class Softmax {
public:
    __aicore__ inline Softmax(){};

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, const SoftmaxTilingData* tilingData);
    __aicore__ inline void Process();

private:
    __aicore__ inline void ProcessRowPath();
    __aicore__ inline void ProcessColumnPath();
    __aicore__ inline void ProcessChunk(int64_t o, int64_t colStart, int64_t colsValid, int64_t wf);
    __aicore__ inline void LoadTile(int64_t gmBase, int64_t rows, int64_t colsValid, int64_t wf);
    __aicore__ inline void StoreTile(int64_t gmBase, int64_t rows, int64_t colsValid, int64_t wf);

    __aicore__ inline void FoldMax(int64_t rows, int64_t wf);
    __aicore__ inline void FoldAdd(int64_t rows, int64_t wf);
    __aicore__ inline void SubBroadcast(const LocalTensor<float>& vec, int64_t rows, int64_t wf);
    __aicore__ inline void MulBroadcast(const LocalTensor<float>& vec, int64_t rows, int64_t wf);

    __aicore__ inline float ReadFirst(const LocalTensor<float>& t);

private:
    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueueX;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outputQueueY;
    TBuf<TPosition::VECCALC> f32Buf_;
    TBuf<TPosition::VECCALC> workBuf_;
    TBuf<TPosition::VECCALC> auxBuf_;

    GlobalTensor<T> inputGMX;
    GlobalTensor<T> outputGMY;

    int64_t outer_ = 0;
    int64_t reduceLen_ = 0;
    int64_t inner_ = 0;
    int64_t innerTile_ = 0;
    int64_t lTile_ = 0;
    int64_t alignedReduce_ = 0;   // 行路径 fp32 归约长度（按 64 对齐）
    int64_t numChunks_ = 0;
    int64_t workItems_ = 0;
    int64_t perCoreWork_ = 0;
    int64_t startItem_ = 0;
    int64_t endItem_ = 0;
};

template <typename T>
__aicore__ inline void Softmax<T>::Init(GM_ADDR x, GM_ADDR y, const SoftmaxTilingData* tilingData)
{
    outer_ = tilingData->outer;
    reduceLen_ = tilingData->reduceLen;
    inner_ = tilingData->inner;
    innerTile_ = tilingData->innerTile;
    lTile_ = tilingData->lTile;
    if (innerTile_ <= 0) {
        innerTile_ = 64;
    }
    if (lTile_ <= 0) {
        lTile_ = 128;
    }
    if (reduceLen_ < 1) {
        reduceLen_ = 1;
    }
    if (inner_ < 1) {
        inner_ = 1;
    }
    if (outer_ < 1) {
        outer_ = 1;
    }

    uint64_t totalElems = static_cast<uint64_t>(outer_) * static_cast<uint64_t>(reduceLen_) *
                          static_cast<uint64_t>(inner_);
    inputGMX.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x), totalElems);
    outputGMY.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(y), totalElems);

    if (inner_ == 1) {
        alignedReduce_ = AlignUpI(reduceLen_, 64);
        numChunks_ = 1;
        workItems_ = outer_;
        pipe.InitBuffer(inputQueueX, BUFFER_NUM, static_cast<uint32_t>(AlignUpI(reduceLen_ * sizeof(T), 32)));
        pipe.InitBuffer(outputQueueY, BUFFER_NUM, static_cast<uint32_t>(AlignUpI(reduceLen_ * sizeof(T), 32)));
        pipe.InitBuffer(f32Buf_, static_cast<uint32_t>(alignedReduce_ * 4));
        pipe.InitBuffer(workBuf_, static_cast<uint32_t>(alignedReduce_ * 4));
        pipe.InitBuffer(auxBuf_, static_cast<uint32_t>(64 * 4));
    } else {
        numChunks_ = CeilDivI(inner_, innerTile_);
        workItems_ = outer_ * numChunks_;
        int64_t wfMax = AlignUpI(innerTile_ * static_cast<int64_t>(sizeof(T)), 32) / static_cast<int64_t>(sizeof(T));
        pipe.InitBuffer(f32Buf_, static_cast<uint32_t>(lTile_ * wfMax * 4));
        pipe.InitBuffer(inputQueueX, BUFFER_NUM, static_cast<uint32_t>(lTile_ * wfMax * sizeof(T)));
        pipe.InitBuffer(outputQueueY, BUFFER_NUM, static_cast<uint32_t>(lTile_ * wfMax * sizeof(T)));
        pipe.InitBuffer(auxBuf_, static_cast<uint32_t>(256 * 4));
    }

    int64_t blockNum = static_cast<int64_t>(GetBlockNum());
    if (blockNum < 1) {
        blockNum = 1;
    }
    perCoreWork_ = CeilDivI(workItems_, blockNum);
    startItem_ = static_cast<int64_t>(GetBlockIdx()) * perCoreWork_;
    endItem_ = startItem_ + perCoreWork_;
    if (endItem_ > workItems_) {
        endItem_ = workItems_;
    }
}

template <typename T>
__aicore__ inline float Softmax<T>::ReadFirst(const LocalTensor<float>& t)
{
    event_t e1 = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_S));
    SetFlag<HardEvent::V_S>(e1);
    WaitFlag<HardEvent::V_S>(e1);
    float v = t.GetValue(0);
    event_t e2 = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::S_V));
    SetFlag<HardEvent::S_V>(e2);
    WaitFlag<HardEvent::S_V>(e2);
    return v;
}

template <typename T>
__aicore__ inline void Softmax<T>::Process()
{
    if (startItem_ >= endItem_) {
        return;
    }
    if (inner_ == 1) {
        ProcessRowPath();
    } else {
        ProcessColumnPath();
    }
}

/* ------------------------------ 行路径 (inner == 1) ------------------------------ */
template <typename T>
__aicore__ inline void Softmax<T>::ProcessRowPath()
{
    const int32_t la = static_cast<int32_t>(alignedReduce_);
    const int32_t l = static_cast<int32_t>(reduceLen_);

    LocalTensor<float> f32 = f32Buf_.Get<float>();
    LocalTensor<float> work = workBuf_.Get<float>();
    LocalTensor<float> aux = auxBuf_.Get<float>();
    LocalTensor<float> maxT = aux[0];
    LocalTensor<float> sumT = aux[32];
    DataCopyPadExtParams<T> padParams;

    for (int64_t idx = startItem_; idx < endItem_; ++idx) {
        int64_t gmOff = idx * reduceLen_;

        LocalTensor<T> inLocal = inputQueueX.AllocTensor<T>();
        DataCopyExtParams inParams(1, static_cast<uint32_t>(reduceLen_ * sizeof(T)), 0, 0, 0);
        DataCopyPad(inLocal, inputGMX[gmOff], inParams, padParams);
        inputQueueX.EnQue(inLocal);
        inLocal = inputQueueX.DeQue<T>();

        // 尾部 padding 车道预置 -inf：整段对齐填充，再拷入有效前缀，避免非 32B 对齐的局部 Duplicate
        Duplicate(f32, NegInfF(), la);
        if constexpr (sizeof(T) == 4) {
            Adds(f32, inLocal, static_cast<T>(0), l);
        } else {
            Cast<float, T>(f32, inLocal, RoundMode::CAST_NONE, static_cast<uint32_t>(l));
        }

        ReduceMax(maxT, f32, work, la);
        float m = ReadFirst(maxT);
        Adds(f32, f32, -m, la);
        Exp(f32, f32, la);
        ReduceSum(sumT, f32, work, la);
        float s = ReadFirst(sumT);
        float inv = 1.0f / s;
        Muls(f32, f32, inv, la);

        LocalTensor<T> outLocal = outputQueueY.AllocTensor<T>();
        if constexpr (sizeof(T) == 4) {
            Adds(outLocal, f32, static_cast<T>(0), l);
        } else {
            Cast<T, float>(outLocal, f32, RoundMode::CAST_RINT, static_cast<uint32_t>(l));
        }
        outputQueueY.EnQue(outLocal);
        outLocal = outputQueueY.DeQue<T>();
        DataCopyExtParams outParams(1, static_cast<uint32_t>(reduceLen_ * sizeof(T)), 0, 0, 0);
        DataCopyPad(outputGMY[gmOff], outLocal, outParams);
        outputQueueY.FreeTensor(outLocal);

        inputQueueX.FreeTensor(inLocal);
    }
}

/* ---------------------------- 列路径 (inner > 1) ---------------------------- */
template <typename T>
__aicore__ inline void Softmax<T>::ProcessColumnPath()
{
    for (int64_t idx = startItem_; idx < endItem_; ++idx) {
        int64_t o = idx / numChunks_;
        int64_t c = idx % numChunks_;
        int64_t colStart = c * innerTile_;
        int64_t colsValid = inner_ - colStart;
        if (colsValid > innerTile_) {
            colsValid = innerTile_;
        }
        int64_t wf = AlignUpI(colsValid * static_cast<int64_t>(sizeof(T)), 32) / static_cast<int64_t>(sizeof(T));
        ProcessChunk(o, colStart, colsValid, wf);
    }
}

template <typename T>
__aicore__ inline void Softmax<T>::LoadTile(int64_t gmBase, int64_t rows, int64_t colsValid, int64_t wf)
{
    LocalTensor<float> f32Tile = f32Buf_.Get<float>();
    DataCopyPadExtParams<T> padParams;
    DataCopyExtParams inParams(static_cast<uint16_t>(rows),
                               static_cast<uint32_t>(colsValid * sizeof(T)),
                               static_cast<uint32_t>((inner_ - colsValid) * sizeof(T)), 0, 0);

    LocalTensor<T> inLocal = inputQueueX.AllocTensor<T>();
    DataCopyPad(inLocal, inputGMX[gmBase], inParams, padParams);
    inputQueueX.EnQue(inLocal);
    inLocal = inputQueueX.DeQue<T>();

    int32_t cnt = static_cast<int32_t>(rows * wf);
    if constexpr (sizeof(T) == 4) {
        Adds(f32Tile, inLocal, static_cast<T>(0), cnt);
    } else {
        Cast<float, T>(f32Tile, inLocal, RoundMode::CAST_NONE, static_cast<uint32_t>(cnt));
    }
    inputQueueX.FreeTensor(inLocal);
}

template <typename T>
__aicore__ inline void Softmax<T>::StoreTile(int64_t gmBase, int64_t rows, int64_t colsValid, int64_t wf)
{
    LocalTensor<float> f32Tile = f32Buf_.Get<float>();
    int32_t cnt = static_cast<int32_t>(rows * wf);

    LocalTensor<T> outLocal = outputQueueY.AllocTensor<T>();
    if constexpr (sizeof(T) == 4) {
        Adds(outLocal, f32Tile, static_cast<T>(0), cnt);
    } else {
        Cast<T, float>(outLocal, f32Tile, RoundMode::CAST_RINT, static_cast<uint32_t>(cnt));
    }
    outputQueueY.EnQue(outLocal);
    outLocal = outputQueueY.DeQue<T>();

    DataCopyExtParams outParams(static_cast<uint16_t>(rows),
                                static_cast<uint32_t>(colsValid * sizeof(T)), 0,
                                static_cast<uint32_t>((inner_ - colsValid) * sizeof(T)), 0);
    DataCopyPad(outputGMY[gmBase], outLocal, outParams);
    outputQueueY.FreeTensor(outLocal);
}

template <typename T>
__aicore__ inline void Softmax<T>::FoldMax(int64_t rows, int64_t wf)
{
    LocalTensor<float> tile = f32Buf_.Get<float>();
    int64_t cur = rows;
    while (cur > 1) {
        int64_t h = cur >> 1;
        Max(tile, tile, tile[static_cast<uint32_t>(h * wf)], static_cast<int32_t>(h * wf));
        if (cur & 1) {
            Max(tile, tile, tile[static_cast<uint32_t>((cur - 1) * wf)], static_cast<int32_t>(wf));
        }
        cur = h;
    }
}

template <typename T>
__aicore__ inline void Softmax<T>::FoldAdd(int64_t rows, int64_t wf)
{
    LocalTensor<float> tile = f32Buf_.Get<float>();
    int64_t cur = rows;
    while (cur > 1) {
        int64_t h = cur >> 1;
        Add(tile, tile, tile[static_cast<uint32_t>(h * wf)], static_cast<int32_t>(h * wf));
        if (cur & 1) {
            Add(tile, tile, tile[static_cast<uint32_t>((cur - 1) * wf)], static_cast<int32_t>(wf));
        }
        cur = h;
    }
}

template <typename T>
__aicore__ inline void Softmax<T>::SubBroadcast(const LocalTensor<float>& vec, int64_t rows, int64_t wf)
{
    LocalTensor<float> tile = f32Buf_.Get<float>();
    for (int64_t r = 0; r < rows; ++r) {
        uint32_t off = static_cast<uint32_t>(r * wf);
        Sub(tile[off], tile[off], vec, static_cast<int32_t>(wf));
    }
}

template <typename T>
__aicore__ inline void Softmax<T>::MulBroadcast(const LocalTensor<float>& vec, int64_t rows, int64_t wf)
{
    LocalTensor<float> tile = f32Buf_.Get<float>();
    for (int64_t r = 0; r < rows; ++r) {
        uint32_t off = static_cast<uint32_t>(r * wf);
        Mul(tile[off], tile[off], vec, static_cast<int32_t>(wf));
    }
}

template <typename T>
__aicore__ inline void Softmax<T>::ProcessChunk(int64_t o, int64_t colStart, int64_t colsValid, int64_t wf)
{
    LocalTensor<float> aux = auxBuf_.Get<float>();
    LocalTensor<float> ones = aux[0];
    LocalTensor<float> colMax = aux[64];
    LocalTensor<float> colSum = aux[128];
    LocalTensor<float> invB = aux[192];

    int32_t wf32 = static_cast<int32_t>(wf);
    Duplicate(ones, 1.0f, wf32);
    Duplicate(colMax, NegInfF(), wf32);
    Duplicate(colSum, 0.0f, wf32);

    // Pass A：列最大值
    for (int64_t r0 = 0; r0 < reduceLen_; r0 += lTile_) {
        int64_t rows = reduceLen_ - r0;
        if (rows > lTile_) {
            rows = lTile_;
        }
        int64_t gmBase = (o * reduceLen_ + r0) * inner_ + colStart;
        LoadTile(gmBase, rows, colsValid, wf);
        FoldMax(rows, wf);
        LocalTensor<float> tile = f32Buf_.Get<float>();
        Max(colMax, colMax, tile, wf32);
    }

    // Pass B：列求和
    for (int64_t r0 = 0; r0 < reduceLen_; r0 += lTile_) {
        int64_t rows = reduceLen_ - r0;
        if (rows > lTile_) {
            rows = lTile_;
        }
        int64_t gmBase = (o * reduceLen_ + r0) * inner_ + colStart;
        LoadTile(gmBase, rows, colsValid, wf);
        SubBroadcast(colMax, rows, wf);
        LocalTensor<float> tile = f32Buf_.Get<float>();
        Exp(tile, tile, static_cast<int32_t>(rows * wf));
        FoldAdd(rows, wf);
        Add(colSum, colSum, tile, wf32);
    }

    // 倒数（NaN/Inf 输入时 colSum 为 NaN -> inv 为 NaN，语义与 torch 一致）
    Div(invB, ones, colSum, wf32);

    // Pass C：归一化并写回
    for (int64_t r0 = 0; r0 < reduceLen_; r0 += lTile_) {
        int64_t rows = reduceLen_ - r0;
        if (rows > lTile_) {
            rows = lTile_;
        }
        int64_t gmBase = (o * reduceLen_ + r0) * inner_ + colStart;
        LoadTile(gmBase, rows, colsValid, wf);
        SubBroadcast(colMax, rows, wf);
        LocalTensor<float> tile = f32Buf_.Get<float>();
        Exp(tile, tile, static_cast<int32_t>(rows * wf));
        MulBroadcast(invB, rows, wf);
        StoreTile(gmBase, rows, colsValid, wf);
    }
}

} // namespace NsSoftmax
#endif // SOFTMAX_H
