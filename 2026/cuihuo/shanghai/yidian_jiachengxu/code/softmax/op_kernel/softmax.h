/*!
 * \file softmax.h
 * \brief Softmax 算子 kernel 类定义
 *
 * 支持 1-5 维任意 shape、任意 dim(含负轴与非末轴)、float16/float32/bfloat16。
 * 数学形式为减最大值的稳定 softmax: y_i = exp(x_i - m) / sum_j exp(x_j - m)。
 * 中间计算全部在 float 下进行, 读写通过 DataCopyPad 支持任意非对齐地址。
 *
 * 特殊值语义(与 float64 参考实现的 x - max(x) 重整行为一致):
 *   切片含 +inf / 全为 -inf / 含 NaN -> 整切片 NaN; -inf 与有限值混合 -> 该位置为 0。
 */

#ifndef SOFTMAX_H
#define SOFTMAX_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "softmax_tiling_data.h"
#include "softmax_tiling_key.h"

namespace NsSoftmax {

using namespace AscendC;

constexpr int32_t BUFFER_NUM = 2;
constexpr int64_t PATH_LAST_DIM = 0;  // inner == 1: 沿最后一维, 行内连续
constexpr int64_t PATH_STRIDED = 1;   // inner > 1: 按 (outer, innerTile) 跨步列切片
constexpr float FLOAT_LOWEST = -3.402823466e38F;

template <typename A, typename B>
struct SameType {
    static constexpr bool value = false;
};
template <typename A>
struct SameType<A, A> {
    static constexpr bool value = true;
};

template <typename T>
class Softmax {
public:
    __aicore__ inline Softmax(){};

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, const SoftmaxTilingData* tilingData);
    __aicore__ inline void Process();

private:
    __aicore__ inline void ProcessRowLastDim(int64_t row);
    __aicore__ inline void ProcessStrided(int64_t outerIdx, int64_t innerStart);
    __aicore__ inline void LoadCast(const GlobalTensor<T>& gm, int64_t offset, int64_t num);
    __aicore__ inline void StoreFromFp32(int64_t offset, int64_t num);
    __aicore__ inline float VecMax(int64_t num);
    __aicore__ inline float VecSum(int64_t num);

private:
    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueueX;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outputQueueY;
    TBuf<TPosition::VECCALC> fp32Buf;    // float 中间计算区
    TBuf<TPosition::VECCALC> workBuf;    // ReduceMax/ReduceSum 临时区
    TBuf<TPosition::VECCALC> maxBuf;     // 跨步路径: 列最大值向量
    TBuf<TPosition::VECCALC> sumBuf;     // 跨步路径: 列求和向量
    TBuf<TPosition::VECCALC> statMaxBuf; // 行路径: max 标量
    TBuf<TPosition::VECCALC> statSumBuf; // 行路径: sum 标量

    GlobalTensor<T> inputGMX;
    GlobalTensor<T> outputGMY;

    int64_t outer_ = 0;
    int64_t axisLen_ = 0;
    int64_t inner_ = 0;
    int64_t path_ = PATH_LAST_DIM;
    int64_t tasksPerCore_ = 0;
    int64_t innerTile_ = 0;
    int64_t rowChunk_ = 0;
};

template <typename T>
__aicore__ inline void Softmax<T>::Init(GM_ADDR x, GM_ADDR y, const SoftmaxTilingData* tilingData)
{
    outer_ = tilingData->outer;
    axisLen_ = tilingData->axisLen;
    inner_ = tilingData->inner;
    path_ = tilingData->path;
    tasksPerCore_ = tilingData->tasksPerCore;
    innerTile_ = tilingData->innerTile;
    rowChunk_ = tilingData->rowChunk;

    inputGMX.SetGlobalBuffer((__gm__ T*)x, tilingData->totalNum);
    outputGMY.SetGlobalBuffer((__gm__ T*)y, tilingData->totalNum);

    // 单趟处理的元素数; DataCopyPad 会在 UB 内补 dummy 至 32B 对齐, 预留 32B 余量
    int64_t n = (path_ == PATH_LAST_DIM) ? rowChunk_ : innerTile_;
    pipe.InitBuffer(inputQueueX, BUFFER_NUM, n * sizeof(T) + 32);
    pipe.InitBuffer(outputQueueY, BUFFER_NUM, n * sizeof(T) + 32);
    pipe.InitBuffer(fp32Buf, n * sizeof(float) + 32);
    pipe.InitBuffer(workBuf, n * sizeof(float) + 32);
    pipe.InitBuffer(maxBuf, n * sizeof(float) + 32);
    pipe.InitBuffer(sumBuf, n * sizeof(float) + 32);
    pipe.InitBuffer(statMaxBuf, 32);
    pipe.InitBuffer(statSumBuf, 32);
}

// 从 GM 搬入 num 个元素并转为 float 写入 fp32Buf
template <typename T>
__aicore__ inline void Softmax<T>::LoadCast(const GlobalTensor<T>& gm, int64_t offset, int64_t num)
{
    LocalTensor<T> in = inputQueueX.AllocTensor<T>();
    DataCopyExtParams copyParams{1, static_cast<uint32_t>(num * sizeof(T)), 0, 0, 0};
    DataCopyPadExtParams<T> padParams{false, 0, 0, static_cast<T>(0)};
    DataCopyPad(in, gm[offset], copyParams, padParams);
    inputQueueX.EnQue(in);
    in = inputQueueX.DeQue<T>();
    LocalTensor<float> f = fp32Buf.Get<float>();
    if constexpr (SameType<T, float>::value) {
        Muls(f, in, 1.0F, num);
    } else {
        Cast(f, in, RoundMode::CAST_NONE, num);
    }
    inputQueueX.FreeTensor(in);
}

// 将 fp32Buf 中 num 个 float 结果转回 T 并搬到 GM
template <typename T>
__aicore__ inline void Softmax<T>::StoreFromFp32(int64_t offset, int64_t num)
{
    LocalTensor<float> f = fp32Buf.Get<float>();
    LocalTensor<T> out = outputQueueY.AllocTensor<T>();
    if constexpr (SameType<T, float>::value) {
        Muls(out, f, 1.0F, num);
    } else if constexpr (SameType<T, half>::value) {
        Cast(out, f, RoundMode::CAST_NONE, num);
    } else {
        Cast(out, f, RoundMode::CAST_RINT, num); // float -> bfloat16
    }
    outputQueueY.EnQue(out);
    out = outputQueueY.DeQue<T>();
    DataCopyExtParams copyParams{1, static_cast<uint32_t>(num * sizeof(T)), 0, 0, 0};
    DataCopyPad(outputGMY[offset], out, copyParams);
    outputQueueY.FreeTensor(out);
}

template <typename T>
__aicore__ inline float Softmax<T>::VecMax(int64_t num)
{
    LocalTensor<float> f = fp32Buf.Get<float>();
    LocalTensor<float> st = statMaxBuf.Get<float>();
    LocalTensor<float> wk = workBuf.Get<float>();
    ReduceMax(st, f, wk, num);
    event_t evt = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_S));
    SetFlag<HardEvent::V_S>(evt);
    WaitFlag<HardEvent::V_S>(evt);
    return st.GetValue(0);
}

template <typename T>
__aicore__ inline float Softmax<T>::VecSum(int64_t num)
{
    LocalTensor<float> f = fp32Buf.Get<float>();
    LocalTensor<float> st = statSumBuf.Get<float>();
    LocalTensor<float> wk = workBuf.Get<float>();
    ReduceSum(st, f, wk, num);
    event_t evt = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_S));
    SetFlag<HardEvent::V_S>(evt);
    WaitFlag<HardEvent::V_S>(evt);
    return st.GetValue(0);
}

// inner == 1: 一行即一个连续切片
template <typename T>
__aicore__ inline void Softmax<T>::ProcessRowLastDim(int64_t row)
{
    int64_t base = row * axisLen_;
    if (axisLen_ <= rowChunk_) {
        // 整行放入 UB, 一趟完成
        LoadCast(inputGMX, base, axisLen_);
        float m = VecMax(axisLen_);
        LocalTensor<float> f = fp32Buf.Get<float>();
        Adds(f, f, -m, axisLen_);
        Exp(f, f, axisLen_);
        float s = VecSum(axisLen_);
        float inv = 1.0F / s;
        Muls(f, f, inv, axisLen_);
        StoreFromFp32(base, axisLen_);
        return;
    }
    // 行超过 UB 容量: 三趟流式 (max -> exp 求和 -> 重算 exp 并归一化)
    float m = FLOAT_LOWEST;
    for (int64_t off = 0; off < axisLen_; off += rowChunk_) {
        int64_t len = axisLen_ - off;
        if (len > rowChunk_) {
            len = rowChunk_;
        }
        LoadCast(inputGMX, base + off, len);
        float cm = VecMax(len);
        if (cm > m) {
            m = cm; // cm 为 NaN 时不更新, NaN 会经 sum 阶段传播
        }
    }
    float s = 0.0F;
    for (int64_t off = 0; off < axisLen_; off += rowChunk_) {
        int64_t len = axisLen_ - off;
        if (len > rowChunk_) {
            len = rowChunk_;
        }
        LoadCast(inputGMX, base + off, len);
        LocalTensor<float> f = fp32Buf.Get<float>();
        Adds(f, f, -m, len);
        Exp(f, f, len);
        float cs = VecSum(len);
        s += cs;
    }
    // 第三趟重新读输入并重算 exp, 避免回读自己写入的中间结果(MTE3->MTE2 无隐式同步)
    float inv = 1.0F / s;
    for (int64_t off = 0; off < axisLen_; off += rowChunk_) {
        int64_t len = axisLen_ - off;
        if (len > rowChunk_) {
            len = rowChunk_;
        }
        LoadCast(inputGMX, base + off, len);
        LocalTensor<float> f = fp32Buf.Get<float>();
        Adds(f, f, -m, len);
        Exp(f, f, len);
        Muls(f, f, inv, len);
        StoreFromFp32(base + off, len);
    }
}

// inner > 1: 固定 (outer, inner 列区间), 沿 axis 维跨步归约
template <typename T>
__aicore__ inline void Softmax<T>::ProcessStrided(int64_t outerIdx, int64_t innerStart)
{
    int64_t len = inner_ - innerStart;
    if (len > innerTile_) {
        len = innerTile_;
    }
    int64_t base = outerIdx * axisLen_ * inner_ + innerStart;
    LocalTensor<float> mx = maxBuf.Get<float>();
    LocalTensor<float> sm = sumBuf.Get<float>();
    LocalTensor<float> f = fp32Buf.Get<float>();

    Duplicate(mx, FLOAT_LOWEST, len);
    Duplicate(sm, 0.0F, len);

    // 第一趟: 列最大值
    for (int64_t a = 0; a < axisLen_; a++) {
        LoadCast(inputGMX, base + a * inner_, len);
        Max(mx, mx, f, len);
    }
    // 第二趟: 列 exp 求和
    for (int64_t a = 0; a < axisLen_; a++) {
        LoadCast(inputGMX, base + a * inner_, len);
        Sub(f, f, mx, len);
        Exp(f, f, len);
        Add(sm, sm, f, len);
    }
    // 第三趟: 归一化并写回
    for (int64_t a = 0; a < axisLen_; a++) {
        LoadCast(inputGMX, base + a * inner_, len);
        Sub(f, f, mx, len);
        Exp(f, f, len);
        Div(f, f, sm, len);
        StoreFromFp32(base + a * inner_, len);
    }
}

template <typename T>
__aicore__ inline void Softmax<T>::Process()
{
    int64_t tileCount = 1;
    int64_t totalTasks = outer_;
    if (path_ == PATH_STRIDED) {
        tileCount = (inner_ + innerTile_ - 1) / innerTile_;
        totalTasks = outer_ * tileCount;
    }
    int64_t start = GetBlockIdx() * tasksPerCore_;
    int64_t end = start + tasksPerCore_;
    if (end > totalTasks) {
        end = totalTasks;
    }
    if (path_ == PATH_LAST_DIM) {
        for (int64_t row = start; row < end; row++) {
            ProcessRowLastDim(row);
        }
    } else {
        for (int64_t t = start; t < end; t++) {
            ProcessStrided(t / tileCount, (t % tileCount) * innerTile_);
        }
    }
}

} // namespace NsSoftmax
#endif // SOFTMAX_H
