/*!
 * \file softmax.h
 * \brief Softmax 算子 kernel 类定义
 *
 * 实现 y_i = exp(x_i) / sum_j(exp(x_j))，沿属性 dim 指定的轴计算。
 * 把输入看成 outer × axisLen × inner 三段：
 *   - outer: 归一化轴之前的维度乘积
 *   - axisLen: 归一化轴长度
 *   - inner: 归一化轴之后的维度乘积（inner == 1 时行为连续，可直接 DMA）
 * 每个 softmax 向量按 (o, i) 编号，第 k 个元素在 GM 中的偏移为
 *   (o * axisLen + k) * inner + i
 *
 * 两种数据布局：
 *   - inner == 1（连续）：一行 DMA 搬入，三趟 max/sum/输出，逐元素向量化。
 *   - inner > 1（跨步）：一次处理 tileV 个相邻向量，
 *     用 2D DataCopyPad 把 [axisLen, tileV] 的矩阵按行搬入 UB，
 *     再按列做向量 Max/Sub/Exp/Add/Mul 完成 softmax，最后 2D DMA 写回。
 *     该路径全程使用 MTE2/MTE3 搬移，不做逐元素标量 GM 访问。
 *
 * 三趟计算（稳定形式，全程 float32）：
 *   1) 求 max(x)
 *   2) 求 sum(exp(x - max))
 *   3) 输出 exp(x - max) / sum
 */

#ifndef SOFTMAX_H
#define SOFTMAX_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "softmax_tiling_data.h"
#include "softmax_tiling_key.h"

namespace NsSoftmax {

using namespace AscendC;

template <typename T>
class Softmax {
public:
    __aicore__ inline Softmax(){};

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, const SoftmaxTilingData* tilingData);
    __aicore__ inline void Process();

private:
    __aicore__ inline void ProcessVector(int64_t v);
    __aicore__ inline void ProcessGroup(int64_t o, int64_t i, int64_t len);
    __aicore__ inline void LoadTile(int64_t v, int64_t k0, int32_t count);
    __aicore__ inline void StoreTile(int64_t v, int64_t k0, int32_t count);
    __aicore__ inline void LoadTileChunk(int64_t o, int64_t i, int64_t len, int64_t k0, int64_t rows);
    __aicore__ inline void StoreTileChunk(int64_t o, int64_t i, int64_t len, int64_t k0, int64_t rows);
    __aicore__ inline void CastToFloat(int32_t count);
    __aicore__ inline void CastFromFloat(int32_t count);
    __aicore__ inline float TileMax(int32_t count);
    __aicore__ inline float TileSum(int32_t count);
    __aicore__ inline int64_t ElemOffset(int64_t v, int64_t k) const;
    __aicore__ inline int64_t TilePitch(int64_t len) const;

    template <AscendC::HardEvent event>
    __aicore__ inline void SetWaitFlag()
    {
        const auto id = pipe_.FetchEventID(event);
        AscendC::SetFlag<event>(id);
        AscendC::WaitFlag<event>(id);
    }

private:
    TPipe pipe_;
    TBuf<TPosition::VECCALC> inBuf_;      // T 类型输入/输出暂存
    TBuf<TPosition::VECCALC> f32Buf_;     // float32 计算缓存
    TBuf<TPosition::VECCALC> tmpBuf_;     // ReduceMax/ReduceSum 临时空间
    TBuf<TPosition::VECCALC> redBuf_;     // ReduceMax/ReduceSum 结果
    TBuf<TPosition::VECCALC> scratchBuf_; // 跨步路径的列向量（max/sum/inv）

    GlobalTensor<T> inputGM_;
    GlobalTensor<T> outputGM_;
    LocalTensor<T> inLocal_;      // 连续路径的 T 类型缓存
    LocalTensor<float> f32Local_; // 连续路径的 float32 缓存
    LocalTensor<float> tmpLocal_;
    LocalTensor<float> redLocal_;
    LocalTensor<T> tileTLocal_;    // 跨步路径的 T 类型 tile（float 时与 tileFLocal_ 相同）
    LocalTensor<float> tileFLocal_; // 跨步路径的 float32 tile
    LocalTensor<float> maxLocal_;  // 每列最大值
    LocalTensor<float> sumLocal_;  // 每列 exp 之和
    LocalTensor<float> invLocal_;  // 每列 1/sum

    int64_t blockFactor_ = 0; // 每个核处理的 softmax 向量个数
    int64_t ubFactor_ = 0;    // 每次 UB 循环处理的元素个数
    int64_t outer_ = 0;
    int64_t axisLen_ = 0;
    int64_t inner_ = 0;
    int64_t tileV_ = 0;   // 跨步路径每个 tile 覆盖的向量（列）数
    int64_t tileRow_ = 0; // 跨步路径每个 tile 的行数
};

template <typename T>
__aicore__ inline void Softmax<T>::Init(GM_ADDR x, GM_ADDR y, const SoftmaxTilingData* tilingData)
{
    blockFactor_ = tilingData->blockFactor;
    ubFactor_ = (tilingData->ubFactor > 0) ? tilingData->ubFactor : 64;
    outer_ = tilingData->outer;
    axisLen_ = tilingData->axisLen;
    inner_ = tilingData->inner;

    inputGM_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x));
    outputGM_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(y));

    pipe_.InitBuffer(f32Buf_, static_cast<uint32_t>(ubFactor_) * static_cast<uint32_t>(sizeof(float)));
    f32Local_ = f32Buf_.Get<float>();
    tileFLocal_ = f32Local_;
    if constexpr (IsSameType<T, float>::value) {
        // float 输入无需类型转换，直接复用 float 缓存
        inLocal_ = f32Local_;
        tileTLocal_ = f32Local_;
    } else {
        pipe_.InitBuffer(inBuf_, static_cast<uint32_t>(ubFactor_) * static_cast<uint32_t>(sizeof(T)));
        inLocal_ = inBuf_.Get<T>();
        tileTLocal_ = inLocal_;
    }

    // ReduceMax 临时空间: CeilAlign(CeilDiv(n, 64) * 2, 8) 个 float
    const int32_t reduceTmpElems = static_cast<int32_t>(((ubFactor_ + 63) / 64) * 2);
    const int32_t reduceTmpAligned = (reduceTmpElems + 7) / 8 * 8;
    pipe_.InitBuffer(tmpBuf_, static_cast<uint32_t>(reduceTmpAligned) * static_cast<uint32_t>(sizeof(float)));
    pipe_.InitBuffer(redBuf_, 8 * sizeof(float));
    tmpLocal_ = tmpBuf_.Get<float>();
    redLocal_ = redBuf_.Get<float>();

    // 跨步路径：按 UB 容量确定每个 tile 的列数 tileV_ 与行数 tileRow_
    if (inner_ > 1) {
        constexpr int64_t MAX_TILE_V = 1024;
        int64_t v = (axisLen_ > 0) ? (ubFactor_ / axisLen_) : 1;
        if (v < 1) {
            v = 1;
        }
        if (v > MAX_TILE_V) {
            v = MAX_TILE_V;
        }
        if (v > inner_) {
            v = inner_;
        }
        tileV_ = v;
        // 每行按 32B 对齐后的元素数作为 UB 行间距（DataCopyPad 每块按 32B 补齐）
        const int64_t pitch = TilePitch(tileV_);
        int64_t rows = (pitch > 0) ? (ubFactor_ / pitch) : 1;
        if (rows < 1) {
            rows = 1;
        }
        if (rows > axisLen_) {
            rows = axisLen_;
        }
        if (rows > 4095) {
            rows = 4095;
        }
        tileRow_ = rows;

        const int64_t scratchElems = 3 * pitch;
        pipe_.InitBuffer(scratchBuf_, static_cast<uint32_t>(scratchElems * static_cast<int64_t>(sizeof(float))));
        LocalTensor<float> scratch = scratchBuf_.Get<float>();
        maxLocal_ = scratch;
        sumLocal_ = scratch[static_cast<uint32_t>(pitch)];
        invLocal_ = scratch[static_cast<uint32_t>(2 * pitch)];
    }
}

template <typename T>
__aicore__ inline int64_t Softmax<T>::TilePitch(int64_t len) const
{
    // DataCopyPad 在 UB 中每块按 32B 对齐存放，行间距为 CeilAlign(len*sizeof(T), 32)
    const int64_t bytes = len * static_cast<int64_t>(sizeof(T));
    return (bytes + 31) / 32 * 32 / static_cast<int64_t>(sizeof(T));
}

template <typename T>
__aicore__ inline int64_t Softmax<T>::ElemOffset(int64_t v, int64_t k) const
{
    const int64_t o = v / inner_;
    const int64_t i = v - o * inner_;
    return (o * axisLen_ + k) * inner_ + i;
}

template <typename T>
__aicore__ inline void Softmax<T>::LoadTile(int64_t v, int64_t k0, int32_t count)
{
    // 连续行：整段 DMA 搬入，非 32B 对齐尾块由 DataCopyPad 处理
    SetWaitFlag<HardEvent::MTE3_MTE2>();
    SetWaitFlag<HardEvent::V_MTE2>();
    DataCopyExtParams copyParams;
    copyParams.blockCount = 1;
    copyParams.blockLen = static_cast<uint32_t>(count) * static_cast<uint32_t>(sizeof(T));
    copyParams.srcStride = 0;
    copyParams.dstStride = 0;
    DataCopyPadExtParams<T> padParams;
    DataCopyPad<T>(inLocal_, inputGM_[ElemOffset(v, k0)], copyParams, padParams);
    SetWaitFlag<HardEvent::MTE2_V>();
    CastToFloat(count);
}

template <typename T>
__aicore__ inline void Softmax<T>::CastToFloat(int32_t count)
{
    if constexpr (IsSameType<T, float>::value) {
        (void)count;
    } else {
        Cast<float, T>(f32Local_, inLocal_, RoundMode::CAST_NONE, static_cast<uint32_t>(count));
        PipeBarrier<PIPE_V>();
    }
}

template <typename T>
__aicore__ inline void Softmax<T>::CastFromFloat(int32_t count)
{
    if constexpr (IsSameType<T, float>::value) {
        (void)count;
    } else {
        constexpr RoundMode roundMode =
            IsSameType<T, bfloat16_t>::value ? RoundMode::CAST_RINT : RoundMode::CAST_NONE;
        Cast<T, float>(inLocal_, f32Local_, roundMode, static_cast<uint32_t>(count));
        PipeBarrier<PIPE_V>();
    }
}

template <typename T>
__aicore__ inline float Softmax<T>::TileMax(int32_t count)
{
    // count < 64 时内部按 repeatTime = 1、bodyCount = count 处理，count = 1 也安全
    ReduceMax<float>(redLocal_, f32Local_, tmpLocal_, count, false);
    SetWaitFlag<HardEvent::V_S>();
    return redLocal_.GetValue(0);
}

template <typename T>
__aicore__ inline float Softmax<T>::TileSum(int32_t count)
{
    ReduceSum<float>(redLocal_, f32Local_, tmpLocal_, count);
    SetWaitFlag<HardEvent::V_S>();
    return redLocal_.GetValue(0);
}

template <typename T>
__aicore__ inline void Softmax<T>::StoreTile(int64_t v, int64_t k0, int32_t count)
{
    SetWaitFlag<HardEvent::V_MTE3>();
    DataCopyExtParams copyParams;
    copyParams.blockCount = 1;
    copyParams.blockLen = static_cast<uint32_t>(count) * static_cast<uint32_t>(sizeof(T));
    copyParams.srcStride = 0;
    copyParams.dstStride = 0;
    DataCopyPad<T>(outputGM_[ElemOffset(v, k0)], inLocal_, copyParams);
}

template <typename T>
__aicore__ inline void Softmax<T>::LoadTileChunk(int64_t o, int64_t i, int64_t len, int64_t k0, int64_t rows)
{
    // 跨步路径：把 [k0, k0+rows) × [i, i+len) 的矩阵按行 DMA 搬入 UB
    const int64_t base = (o * axisLen_ + k0) * inner_ + i;
    SetWaitFlag<HardEvent::MTE3_MTE2>();
    SetWaitFlag<HardEvent::V_MTE2>();
    DataCopyExtParams copyParams;
    copyParams.blockCount = static_cast<uint16_t>(rows);
    copyParams.blockLen = static_cast<uint32_t>(len * static_cast<int64_t>(sizeof(T)));
    copyParams.srcStride = static_cast<uint32_t>((inner_ - len) * static_cast<int64_t>(sizeof(T)));
    copyParams.dstStride = 0;
    DataCopyPadExtParams<T> padParams;
    DataCopyPad<T>(tileTLocal_, inputGM_[base], copyParams, padParams);
    SetWaitFlag<HardEvent::MTE2_V>();
    if constexpr (!IsSameType<T, float>::value) {
        const int64_t pitch = TilePitch(len);
        Cast<float, T>(
            tileFLocal_, tileTLocal_, RoundMode::CAST_NONE, static_cast<uint32_t>(pitch * rows));
        PipeBarrier<PIPE_V>();
    }
}

template <typename T>
__aicore__ inline void Softmax<T>::StoreTileChunk(int64_t o, int64_t i, int64_t len, int64_t k0, int64_t rows)
{
    const int64_t base = (o * axisLen_ + k0) * inner_ + i;
    if constexpr (!IsSameType<T, float>::value) {
        const int64_t pitch = TilePitch(len);
        constexpr RoundMode roundMode =
            IsSameType<T, bfloat16_t>::value ? RoundMode::CAST_RINT : RoundMode::CAST_NONE;
        Cast<T, float>(
            tileTLocal_, tileFLocal_, roundMode, static_cast<uint32_t>(pitch * rows));
        PipeBarrier<PIPE_V>();
    }
    SetWaitFlag<HardEvent::V_MTE3>();
    DataCopyExtParams copyParams;
    copyParams.blockCount = static_cast<uint16_t>(rows);
    copyParams.blockLen = static_cast<uint32_t>(len * static_cast<int64_t>(sizeof(T)));
    // UB 中每块按 32B 补齐，相邻块间距正好等于 CeilAlign(blockLen, 32)，故 srcStride = 0
    copyParams.srcStride = 0;
    copyParams.dstStride = static_cast<uint32_t>((inner_ - len) * static_cast<int64_t>(sizeof(T)));
    DataCopyPad<T>(outputGM_[base], tileTLocal_, copyParams);
}

template <typename T>
__aicore__ inline void Softmax<T>::ProcessVector(int64_t v)
{
    // 第一轮：求该向量的最大值
    float maximum = -__builtin_inff();
    for (int64_t k0 = 0; k0 < axisLen_; k0 += ubFactor_) {
        const int64_t remain = axisLen_ - k0;
        const int32_t count = static_cast<int32_t>((remain < ubFactor_) ? remain : ubFactor_);
        LoadTile(v, k0, count);
        const float tileMax = TileMax(count);
        maximum = (maximum > tileMax) ? maximum : tileMax;
    }

    // 第二轮：求 sum(exp(x - max))
    float sum = 0.0f;
    for (int64_t k0 = 0; k0 < axisLen_; k0 += ubFactor_) {
        const int64_t remain = axisLen_ - k0;
        const int32_t count = static_cast<int32_t>((remain < ubFactor_) ? remain : ubFactor_);
        LoadTile(v, k0, count);
        Adds(f32Local_, f32Local_, -maximum, count);
        PipeBarrier<PIPE_V>();
        Exp(f32Local_, f32Local_, count);
        PipeBarrier<PIPE_V>();
        sum += TileSum(count);
    }

    // 第三轮：y = exp(x - max) / sum
    const float invSum = 1.0f / sum;
    for (int64_t k0 = 0; k0 < axisLen_; k0 += ubFactor_) {
        const int64_t remain = axisLen_ - k0;
        const int32_t count = static_cast<int32_t>((remain < ubFactor_) ? remain : ubFactor_);
        LoadTile(v, k0, count);
        Adds(f32Local_, f32Local_, -maximum, count);
        PipeBarrier<PIPE_V>();
        Exp(f32Local_, f32Local_, count);
        PipeBarrier<PIPE_V>();
        Muls(f32Local_, f32Local_, invSum, count);
        PipeBarrier<PIPE_V>();
        CastFromFloat(count);
        StoreTile(v, k0, count);
    }
}

template <typename T>
__aicore__ inline void Softmax<T>::ProcessGroup(int64_t o, int64_t i, int64_t len)
{
    const int64_t pitch = TilePitch(len);
    const int32_t cols = static_cast<int32_t>(len);

    // 第一轮：按列求最大值 maxVec[j] = max_k x[k][j]
    Duplicate(maxLocal_, -3.4028235e38f, cols);
    PipeBarrier<PIPE_V>();
    for (int64_t k0 = 0; k0 < axisLen_; k0 += tileRow_) {
        const int64_t rows = ((axisLen_ - k0) < tileRow_) ? (axisLen_ - k0) : tileRow_;
        LoadTileChunk(o, i, len, k0, rows);
        for (int64_t r = 0; r < rows; ++r) {
            Max(maxLocal_, maxLocal_, tileFLocal_[static_cast<uint32_t>(r * pitch)], cols);
            PipeBarrier<PIPE_V>();
        }
    }

    // 第二轮：sumVec[j] = sum_k exp(x[k][j] - maxVec[j])
    Duplicate(sumLocal_, 0.0f, cols);
    PipeBarrier<PIPE_V>();
    for (int64_t k0 = 0; k0 < axisLen_; k0 += tileRow_) {
        const int64_t rows = ((axisLen_ - k0) < tileRow_) ? (axisLen_ - k0) : tileRow_;
        LoadTileChunk(o, i, len, k0, rows);
        for (int64_t r = 0; r < rows; ++r) {
            LocalTensor<float> row = tileFLocal_[static_cast<uint32_t>(r * pitch)];
            Sub(row, row, maxLocal_, cols);
            PipeBarrier<PIPE_V>();
            Exp(row, row, cols);
            PipeBarrier<PIPE_V>();
            Add(sumLocal_, sumLocal_, row, cols);
            PipeBarrier<PIPE_V>();
        }
    }

    // 第三轮：y[k][j] = exp(x[k][j] - maxVec[j]) / sumVec[j]
    Duplicate(invLocal_, 1.0f, cols);
    PipeBarrier<PIPE_V>();
    Div(invLocal_, invLocal_, sumLocal_, cols);
    PipeBarrier<PIPE_V>();
    for (int64_t k0 = 0; k0 < axisLen_; k0 += tileRow_) {
        const int64_t rows = ((axisLen_ - k0) < tileRow_) ? (axisLen_ - k0) : tileRow_;
        LoadTileChunk(o, i, len, k0, rows);
        for (int64_t r = 0; r < rows; ++r) {
            LocalTensor<float> row = tileFLocal_[static_cast<uint32_t>(r * pitch)];
            Sub(row, row, maxLocal_, cols);
            PipeBarrier<PIPE_V>();
            Exp(row, row, cols);
            PipeBarrier<PIPE_V>();
            Mul(row, row, invLocal_, cols);
            PipeBarrier<PIPE_V>();
        }
        StoreTileChunk(o, i, len, k0, rows);
    }
}

template <typename T>
__aicore__ inline void Softmax<T>::Process()
{
    if (blockFactor_ <= 0 || outer_ <= 0 || axisLen_ <= 0 || inner_ <= 0) {
        // 空张量或无需计算
        return;
    }
    const int64_t vecNum = outer_ * inner_;
    const int64_t start = static_cast<int64_t>(GetBlockIdx()) * blockFactor_;
    if (start >= vecNum) {
        return;
    }
    const int64_t end = (start + blockFactor_ < vecNum) ? (start + blockFactor_) : vecNum;

    if (inner_ == 1) {
        for (int64_t v = start; v < end; ++v) {
            ProcessVector(v);
        }
        return;
    }

    // 跨步路径：按列分组处理，组内同时完成多个 softmax 向量
    int64_t v = start;
    while (v < end) {
        const int64_t o = v / inner_;
        const int64_t i = v - o * inner_;
        int64_t len = inner_ - i;
        if (len > tileV_) {
            len = tileV_;
        }
        if (len > end - v) {
            len = end - v;
        }
        ProcessGroup(o, i, len);
        v += len;
    }
}

} // namespace NsSoftmax
#endif // SOFTMAX_H
