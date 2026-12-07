/*!
 * \file softmax.h
 * \brief Softmax 算子 kernel 类定义
 *
 * 计算式（数值稳定形式）：
 *     m_i = max_j x[i][j]
 *     y[i][j] = exp(x[i][j] - m_i) / sum_j exp(x[i][j] - m_i)
 *
 * 输入按 [O, A, I] 三维理解，A 为 softmax 轴（dim 归一化后得到）：
 *   mode 0（LAST, I == 1）：逐行做 Level-2 规约，行内补齐到 32B 后用向量指令做
 *                          减 max、exp、除 sum；一次搬运 rowChunk 行。
 *   mode 1（NONLAST, I > 1）：以 (o, iTile) 为任务，沿 A 轴三趟流式处理：
 *                          第 1 趟求列 max、第 2 趟求 exp 列和、第 3 趟做除法并写回。
 *
 * 同步：本 kernel 的分段结构为「搬运 -> 计算 -> 搬运」，且逐行规约结果需要被标量
 * 读出后再参与向量运算，因此统一使用 PipeBarrier<PIPE_ALL>() 做段间/标量-向量同步，
 * 保证正确性且不依赖事件 ID 分配。
 */

#ifndef SOFTMAX_H
#define SOFTMAX_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "softmax_tiling_data.h"
#include "softmax_tiling_key.h"

namespace NsSoftmax {

using namespace AscendC;

// Level-2 规约单次可处理的元素数上限，超过后分段规约再在标量域合并
constexpr int64_t RED_SEG = 8192;
// 规约临时 buffer 的 float 元素数（8KB），host 端 UB 预算与此保持一致
constexpr int64_t RED_TMP_FLOATS = 2048;
// UB 申请对齐粒度（字节）
constexpr int64_t UB_ALIGN_BYTES = 32;

template <typename T>
class Softmax {
public:
    __aicore__ inline Softmax() {}

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, const SoftmaxTilingData* tilingData);
    __aicore__ inline void Process();

private:
    __aicore__ inline LocalTensor<float> FloatView();
    __aicore__ inline float RowMax(const LocalTensor<float>& row, int64_t len, const LocalTensor<float>& tmp,
                                   const LocalTensor<float>& dst);
    __aicore__ inline float RowSum(const LocalTensor<float>& row, int64_t len, const LocalTensor<float>& tmp,
                                   const LocalTensor<float>& dst);

    __aicore__ inline void ProcessLastAxis();
    __aicore__ inline void ProcessNonLastAxis();
    __aicore__ inline void LoadSlice(int64_t o, int64_t aStart, int64_t rows, int64_t colStart, int64_t colLen,
                                     int64_t alignCols);
    __aicore__ inline void StoreSlice(int64_t o, int64_t aStart, int64_t rows, int64_t colStart, int64_t colLen,
                                      int64_t alignCols);

    __aicore__ inline static uint32_t AlignUp32(int64_t bytes)
    {
        int64_t v = (bytes + UB_ALIGN_BYTES - 1) / UB_ALIGN_BYTES * UB_ALIGN_BYTES;
        if (v < UB_ALIGN_BYTES) {
            v = UB_ALIGN_BYTES;
        }
        return static_cast<uint32_t>(v);
    }

private:
    TPipe pipe_;
    TBuf<TPosition::VECIN> bufIn_;    // 输入/输出 dtype 的搬运 buffer
    TBuf<TPosition::VECCALC> bufF_;   // float 计算 buffer（16bit 输入时使用）
    TBuf<TPosition::VECCALC> bufTmp_; // 规约临时区 + NONLAST 的列 max/sum 累加器

    GlobalTensor<T> gmX_;
    GlobalTensor<T> gmY_;

    int64_t totalNum_ = 0;
    int64_t outer_ = 0;
    int64_t axis_ = 0;
    int64_t inner_ = 0;
    int64_t mode_ = 0;
    int64_t strideRow_ = 0;
    int64_t rowChunk_ = 0;
    int64_t taskCount_ = 0;
    int64_t iTile_ = 0;
    int64_t aChunk_ = 0;
};

template <typename T>
__aicore__ inline LocalTensor<float> Softmax<T>::FloatView()
{
    if constexpr (sizeof(T) == sizeof(float)) {
        return bufIn_.template Get<T>();
    } else {
        return bufF_.template Get<float>();
    }
}

template <typename T>
__aicore__ inline void Softmax<T>::Init(GM_ADDR x, GM_ADDR y, const SoftmaxTilingData* tilingData)
{
    totalNum_ = tilingData->totalNum;
    outer_ = tilingData->outer;
    axis_ = tilingData->axis;
    inner_ = tilingData->inner;
    mode_ = tilingData->mode;
    strideRow_ = tilingData->strideRow;
    rowChunk_ = tilingData->rowChunk;
    taskCount_ = tilingData->taskCount;
    iTile_ = tilingData->iTile;
    aChunk_ = tilingData->aChunk;

    gmX_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x), totalNum_);
    gmY_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(y), totalNum_);

    constexpr int64_t itemSize = static_cast<int64_t>(sizeof(T));
    int64_t inBytes = 0;
    int64_t fBytes = 0;
    int64_t accFloats = 0;
    if (mode_ == 0) {
        inBytes = rowChunk_ * strideRow_ * itemSize;
        fBytes = (itemSize == 4) ? UB_ALIGN_BYTES : rowChunk_ * strideRow_ * 4;
    } else {
        inBytes = aChunk_ * iTile_ * itemSize;
        fBytes = (itemSize == 4) ? UB_ALIGN_BYTES : aChunk_ * iTile_ * 4;
        accFloats = 2 * iTile_;
    }
    pipe_.InitBuffer(bufIn_, AlignUp32(inBytes));
    pipe_.InitBuffer(bufF_, AlignUp32(fBytes));
    pipe_.InitBuffer(bufTmp_, AlignUp32((RED_TMP_FLOATS + 8 + accFloats) * 4));
}

template <typename T>
__aicore__ inline float Softmax<T>::RowMax(const LocalTensor<float>& row, int64_t len, const LocalTensor<float>& tmp,
                                           const LocalTensor<float>& dst)
{
    if (len <= RED_SEG) {
        ReduceMax(dst, row, tmp, static_cast<int32_t>(len), false);
        PipeBarrier<PIPE_ALL>();
        return dst.GetValue(0);
    }
    float best = 0.0f;
    bool first = true;
    int64_t off = 0;
    while (off < len) {
        int64_t seg = len - off;
        if (seg > RED_SEG) {
            seg = RED_SEG;
        }
        ReduceMax(dst, row[static_cast<int32_t>(off)], tmp, static_cast<int32_t>(seg), false);
        PipeBarrier<PIPE_ALL>();
        float v = dst.GetValue(0);
        if (first || v > best || v != v) {
            best = v;
        }
        first = false;
        off += seg;
    }
    return best;
}

template <typename T>
__aicore__ inline float Softmax<T>::RowSum(const LocalTensor<float>& row, int64_t len, const LocalTensor<float>& tmp,
                                           const LocalTensor<float>& dst)
{
    if (len <= RED_SEG) {
        ReduceSum(dst, row, tmp, static_cast<int32_t>(len));
        PipeBarrier<PIPE_ALL>();
        return dst.GetValue(0);
    }
    float acc = 0.0f;
    int64_t off = 0;
    while (off < len) {
        int64_t seg = len - off;
        if (seg > RED_SEG) {
            seg = RED_SEG;
        }
        ReduceSum(dst, row[static_cast<int32_t>(off)], tmp, static_cast<int32_t>(seg));
        PipeBarrier<PIPE_ALL>();
        acc += dst.GetValue(0);
        off += seg;
    }
    return acc;
}

template <typename T>
__aicore__ inline void Softmax<T>::ProcessLastAxis()
{
    const int64_t axisLen = axis_;
    const int64_t strideRow = strideRow_;
    const int64_t rows = outer_;

    int64_t blockDim = static_cast<int64_t>(GetBlockNum());
    if (blockDim < 1) {
        blockDim = 1;
    }
    int64_t rowsPerCore = (rows + blockDim - 1) / blockDim;
    int64_t rowBegin = static_cast<int64_t>(GetBlockIdx()) * rowsPerCore;
    int64_t rowEnd = rowBegin + rowsPerCore;
    if (rowEnd > rows) {
        rowEnd = rows;
    }
    if (rowBegin >= rowEnd) {
        return;
    }

    LocalTensor<T> xT = bufIn_.template Get<T>();
    LocalTensor<float> xF = FloatView();
    LocalTensor<float> tmpAll = bufTmp_.template Get<float>();
    LocalTensor<float> redTmp = tmpAll;
    LocalTensor<float> redDst = tmpAll[static_cast<int32_t>(RED_TMP_FLOATS)];

    const int64_t rowBytes = axisLen * static_cast<int64_t>(sizeof(T));
    DataCopyPadExtParams<T> padParams(true, 0, static_cast<uint8_t>(strideRow - axisLen), static_cast<T>(0));

    int64_t row = rowBegin;
    while (row < rowEnd) {
        int64_t n = rowEnd - row;
        if (n > rowChunk_) {
            n = rowChunk_;
        }
        int64_t base = row * axisLen;

        PipeBarrier<PIPE_ALL>();
        DataCopyPad(xT, gmX_[base], DataCopyExtParams(static_cast<uint16_t>(n), static_cast<uint32_t>(rowBytes), 0, 0, 0),
                    padParams);
        PipeBarrier<PIPE_ALL>();

        if constexpr (sizeof(T) != sizeof(float)) {
            Cast(xF, xT, RoundMode::CAST_NONE, static_cast<uint32_t>(n * strideRow));
        }

        // 逐行求 max 并减去 max：pad 区域不参与，故不会影响结果
        for (int64_t r = 0; r < n; ++r) {
            LocalTensor<float> rowT = xF[static_cast<int32_t>(r * strideRow)];
            float m = RowMax(rowT, axisLen, redTmp, redDst);
            PipeBarrier<PIPE_ALL>();
            Adds(rowT, rowT, -m, static_cast<uint32_t>(axisLen));
        }

        Exp(xF, xF, static_cast<uint32_t>(n * strideRow));

        // 逐行求 exp 和并做除法
        for (int64_t r = 0; r < n; ++r) {
            LocalTensor<float> rowT = xF[static_cast<int32_t>(r * strideRow)];
            float s = RowSum(rowT, axisLen, redTmp, redDst);
            PipeBarrier<PIPE_ALL>();
            float inv = 1.0f / s;
            Muls(rowT, rowT, inv, static_cast<uint32_t>(axisLen));
        }

        if constexpr (sizeof(T) != sizeof(float)) {
            Cast(xT, xF, RoundMode::CAST_RINT, static_cast<uint32_t>(n * strideRow));
        }

        PipeBarrier<PIPE_ALL>();
        if (strideRow == axisLen) {
            // 行内已 32B 对齐，整块搬出
            DataCopyPad(gmY_[base], xT,
                        DataCopyExtParams(static_cast<uint16_t>(n), static_cast<uint32_t>(rowBytes), 0, 0, 0));
        } else {
            // 行内有补齐，逐行搬出（每行 UB 起始地址仍为 32B 对齐）
            for (int64_t r = 0; r < n; ++r) {
                DataCopyPad(gmY_[base + r * axisLen], xT[static_cast<int32_t>(r * strideRow)],
                            DataCopyExtParams(1, static_cast<uint32_t>(rowBytes), 0, 0, 0));
            }
        }
        row += n;
    }
    PipeBarrier<PIPE_ALL>();
}

template <typename T>
__aicore__ inline void Softmax<T>::LoadSlice(int64_t o, int64_t aStart, int64_t rows, int64_t colStart, int64_t colLen,
                                             int64_t alignCols)
{
    LocalTensor<T> xT = bufIn_.template Get<T>();
    int64_t gmBase = (o * axis_ + aStart) * inner_ + colStart;
    uint32_t gmGap = static_cast<uint32_t>((inner_ - colLen) * static_cast<int64_t>(sizeof(T)));

    DataCopyPadExtParams<T> padParams(true, 0, static_cast<uint8_t>(alignCols - colLen), static_cast<T>(0));
    PipeBarrier<PIPE_ALL>();
    DataCopyPad(xT, gmX_[gmBase],
                DataCopyExtParams(static_cast<uint16_t>(rows), static_cast<uint32_t>(colLen * static_cast<int64_t>(sizeof(T))),
                                  gmGap, 0, 0),
                padParams);
    PipeBarrier<PIPE_ALL>();

    if constexpr (sizeof(T) != sizeof(float)) {
        Cast(FloatView(), xT, RoundMode::CAST_NONE, static_cast<uint32_t>(rows * alignCols));
    }
}

template <typename T>
__aicore__ inline void Softmax<T>::StoreSlice(int64_t o, int64_t aStart, int64_t rows, int64_t colStart, int64_t colLen,
                                              int64_t alignCols)
{
    LocalTensor<T> xT = bufIn_.template Get<T>();
    int64_t gmBase = (o * axis_ + aStart) * inner_ + colStart;
    uint32_t colBytes = static_cast<uint32_t>(colLen * static_cast<int64_t>(sizeof(T)));

    PipeBarrier<PIPE_ALL>();
    if (alignCols == colLen) {
        uint32_t gmGap = static_cast<uint32_t>((inner_ - colLen) * static_cast<int64_t>(sizeof(T)));
        DataCopyPad(gmY_[gmBase], xT, DataCopyExtParams(static_cast<uint16_t>(rows), colBytes, 0, gmGap, 0));
    } else {
        for (int64_t r = 0; r < rows; ++r) {
            DataCopyPad(gmY_[gmBase + r * inner_], xT[static_cast<int32_t>(r * alignCols)],
                        DataCopyExtParams(1, colBytes, 0, 0, 0));
        }
    }
    PipeBarrier<PIPE_ALL>();
}

template <typename T>
__aicore__ inline void Softmax<T>::ProcessNonLastAxis()
{
    const int64_t axisLen = axis_;
    const int64_t innerLen = inner_;
    const int64_t iTile = iTile_;
    const int64_t nTiles = (innerLen + iTile - 1) / iTile;

    int64_t blockDim = static_cast<int64_t>(GetBlockNum());
    if (blockDim < 1) {
        blockDim = 1;
    }
    int64_t tasksPerCore = (taskCount_ + blockDim - 1) / blockDim;
    int64_t taskBegin = static_cast<int64_t>(GetBlockIdx()) * tasksPerCore;
    int64_t taskEnd = taskBegin + tasksPerCore;
    if (taskEnd > taskCount_) {
        taskEnd = taskCount_;
    }
    if (taskBegin >= taskEnd) {
        return;
    }

    LocalTensor<float> xF = FloatView();
    LocalTensor<T> xT = bufIn_.template Get<T>();
    LocalTensor<float> tmpAll = bufTmp_.template Get<float>();
    LocalTensor<float> redTmp = tmpAll;
    LocalTensor<float> accMax = tmpAll[static_cast<int32_t>(RED_TMP_FLOATS + 8)];
    LocalTensor<float> accSum = accMax[static_cast<int32_t>(iTile)];

    for (int64_t task = taskBegin; task < taskEnd; ++task) {
        int64_t o = task / nTiles;
        int64_t ti = task % nTiles;
        int64_t colStart = ti * iTile;
        int64_t colLen = innerLen - colStart;
        if (colLen > iTile) {
            colLen = iTile;
        }
        // UB 中每行的补齐列数必须使行首地址满足 32B 对齐（fp32 -> 8，16bit -> 16）
        constexpr int64_t kBlockElem = 32 / static_cast<int64_t>(sizeof(T));
        int64_t alignCols = (colLen + kBlockElem - 1) / kBlockElem * kBlockElem;
        uint32_t lenU = static_cast<uint32_t>(colLen);

        // ---- 第 1 趟：沿 A 轴求列最大值 ----
        int64_t a0 = 0;
        bool firstChunk = true;
        while (a0 < axisLen) {
            int64_t n = axisLen - a0;
            if (n > aChunk_) {
                n = aChunk_;
            }
            LoadSlice(o, a0, n, colStart, colLen, alignCols);
            for (int64_t r = 0; r < n; ++r) {
                LocalTensor<float> row = xF[static_cast<int32_t>(r * alignCols)];
                if (firstChunk && r == 0) {
                    Muls(accMax, row, 1.0f, lenU);
                } else {
                    Max(accMax, accMax, row, lenU);
                }
            }
            firstChunk = false;
            a0 += n;
        }

        // ---- 第 2 趟：沿 A 轴累加 exp(x - max) ----
        Duplicate(accSum, 0.0f, lenU);
        a0 = 0;
        while (a0 < axisLen) {
            int64_t n = axisLen - a0;
            if (n > aChunk_) {
                n = aChunk_;
            }
            LoadSlice(o, a0, n, colStart, colLen, alignCols);
            for (int64_t r = 0; r < n; ++r) {
                LocalTensor<float> row = xF[static_cast<int32_t>(r * alignCols)];
                Sub(row, row, accMax, lenU);
            }
            Exp(xF, xF, static_cast<uint32_t>(n * alignCols));
            for (int64_t r = 0; r < n; ++r) {
                LocalTensor<float> row = xF[static_cast<int32_t>(r * alignCols)];
                Add(accSum, accSum, row, lenU);
            }
            a0 += n;
        }

        // ---- 第 3 趟：再做一次 exp(x - max) / sum 并写回 ----
        a0 = 0;
        while (a0 < axisLen) {
            int64_t n = axisLen - a0;
            if (n > aChunk_) {
                n = aChunk_;
            }
            LoadSlice(o, a0, n, colStart, colLen, alignCols);
            for (int64_t r = 0; r < n; ++r) {
                LocalTensor<float> row = xF[static_cast<int32_t>(r * alignCols)];
                Sub(row, row, accMax, lenU);
            }
            Exp(xF, xF, static_cast<uint32_t>(n * alignCols));
            for (int64_t r = 0; r < n; ++r) {
                LocalTensor<float> row = xF[static_cast<int32_t>(r * alignCols)];
                Div(row, row, accSum, lenU);
            }
            if constexpr (sizeof(T) != sizeof(float)) {
                Cast(xT, xF, RoundMode::CAST_RINT, static_cast<uint32_t>(n * alignCols));
            }
            StoreSlice(o, a0, n, colStart, colLen, alignCols);
            a0 += n;
        }
    }
    PipeBarrier<PIPE_ALL>();
}

template <typename T>
__aicore__ inline void Softmax<T>::Process()
{
    if (totalNum_ <= 0) {
        return;
    }
    if (mode_ == 0) {
        ProcessLastAxis();
    } else {
        ProcessNonLastAxis();
    }
}

} // namespace NsSoftmax
#endif // SOFTMAX_H
