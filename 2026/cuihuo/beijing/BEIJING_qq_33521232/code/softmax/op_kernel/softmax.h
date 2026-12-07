#pragma once
#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "softmax_tiling_data.h"
#include "softmax_tiling_key.h"

namespace NsSoftmax {
using namespace AscendC;

// Largest contiguous slice (in float elements) kept resident in UB.
constexpr int32_t ROW_FLOATS = SOFTMAX_UB_ELEMENTS;
// Columns handled by one task.  Must match the host tiling: ceil(inner / 256).
constexpr int32_t COLUMN_TILE = SOFTMAX_COLUMN_TILE;
// Scratch space for the Level-2 reduction temporary buffer (count / 32 floats).
constexpr int32_t REDUCE_TMP_FLOATS = 2048;
constexpr float NEG_INF = -3.402823466e38f;

template <HardEvent event>
__aicore__ inline void Fence()
{
    SetFlag<event>(EVENT_ID0);
    WaitFlag<event>(EVENT_ID0);
}

template <typename T>
class Kernel {
    // FP32 can be processed in place, 16-bit inputs are widened to float.
    static constexpr bool kFloatInPlace = sizeof(T) == sizeof(float);
    // Elements per 32B block, i.e. the alignment granularity of UB rows.
    static constexpr int32_t kBlockElems = static_cast<int32_t>(32u / sizeof(T));

    TPipe pipe;
    TBuf<TPosition::VECCALC> stripBuf;
    TBuf<TPosition::VECCALC> inputBuf, workBuf, maxBuf, sumBuf, tmpBuf;
    GlobalTensor<T> input, output;
    LocalTensor<T> raw;
    LocalTensor<float> values, maxima, sums, reduceTmp;

    // ---- data movement --------------------------------------------------------
    // One contiguous burst of `count` elements in, widened to float in `values`.
    __aicore__ inline void CopyIn1D(int64_t offset, int32_t count)
    {
        DataCopyExtParams copy{1, static_cast<uint32_t>(count * sizeof(T)), 0, 0, 0};
        DataCopyPadExtParams<T> pad{};
        Fence<HardEvent::V_MTE2>();
        DataCopyPad(raw, input[offset], copy, pad);
        Fence<HardEvent::MTE2_V>();
        if constexpr (!kFloatInPlace) {
            Cast(values, raw, RoundMode::CAST_NONE, count);
            PipeBarrier<PIPE_V>();
        }
    }

    // `count` normalised values out, narrowed back to the storage type.
    __aicore__ inline void CopyOut1D(int64_t offset, int32_t count)
    {
        if constexpr (!kFloatInPlace) {
            Cast(raw, values, RoundMode::CAST_RINT, count);
            PipeBarrier<PIPE_V>();
        }
        Fence<HardEvent::V_MTE3>();
        DataCopyExtParams copy{1, static_cast<uint32_t>(count * sizeof(T)), 0, 0, 0};
        DataCopyPad(output[offset], raw, copy);
        Fence<HardEvent::MTE3_MTE2>();
    }

    // Row already resident in `values`: max, exp(x - max), sum, scale.  Vector
    // reductions replace the per-element scalar scans, and the exponentials are
    // scaled straight out of UB so the row is only read/written once.
    __aicore__ inline void NormalizeResident(int32_t count)
    {
        ReduceMax(maxima, values, reduceTmp, count);
        Fence<HardEvent::V_S>();
        const float peak = maxima.GetValue(0);
        Fence<HardEvent::S_V>();

        Adds(values, values, -peak, count);
        PipeBarrier<PIPE_V>();
        Exp(values, values, count);
        PipeBarrier<PIPE_V>();

        ReduceSum(maxima, values, reduceTmp, count);
        Fence<HardEvent::V_S>();
        const float total = maxima.GetValue(0);
        Fence<HardEvent::S_V>();

        Muls(values, values, 1.0f / total, count);
        PipeBarrier<PIPE_V>();
    }

    // Softmax over a contiguous slice (inner == 1).
    __aicore__ inline void Row(int64_t base, int64_t length)
    {
        if (length <= ROW_FLOATS) {
            CopyIn1D(base, static_cast<int32_t>(length));
            NormalizeResident(static_cast<int32_t>(length));
            CopyOut1D(base, static_cast<int32_t>(length));
            return;
        }

        // Rows too long for UB: three passes over UB-sized chunks, still using
        // vector reductions instead of scalar scans.
        float peak = NEG_INF;
        for (int64_t k = 0; k < length; k += ROW_FLOATS) {
            const int32_t n = static_cast<int32_t>(length - k < ROW_FLOATS ? length - k : ROW_FLOATS);
            CopyIn1D(base + k, n);
            ReduceMax(maxima, values, reduceTmp, n);
            Fence<HardEvent::V_S>();
            const float chunkPeak = maxima.GetValue(0);
            Fence<HardEvent::S_V>();
            if (chunkPeak > peak) peak = chunkPeak;
        }
        float total = 0.0f;
        for (int64_t k = 0; k < length; k += ROW_FLOATS) {
            const int32_t n = static_cast<int32_t>(length - k < ROW_FLOATS ? length - k : ROW_FLOATS);
            CopyIn1D(base + k, n);
            Adds(values, values, -peak, n);
            PipeBarrier<PIPE_V>();
            Exp(values, values, n);
            PipeBarrier<PIPE_V>();
            ReduceSum(maxima, values, reduceTmp, n);
            Fence<HardEvent::V_S>();
            total += maxima.GetValue(0);
            Fence<HardEvent::S_V>();
        }
        const float scale = 1.0f / total;
        for (int64_t k = 0; k < length; k += ROW_FLOATS) {
            const int32_t n = static_cast<int32_t>(length - k < ROW_FLOATS ? length - k : ROW_FLOATS);
            CopyIn1D(base + k, n);
            Adds(values, values, -peak, n);
            PipeBarrier<PIPE_V>();
            Exp(values, values, n);
            PipeBarrier<PIPE_V>();
            Muls(values, values, scale, n);
            PipeBarrier<PIPE_V>();
            CopyOut1D(base + k, n);
        }
    }

    // Fallback for a strip that cannot use strided DMA or the extra UB buffer.
    __aicore__ inline void Columns(int64_t base, int64_t rows, int64_t stride, int n)
    {
        Duplicate(maxima, NEG_INF, n);
        Duplicate(sums, 0.0f, n);
        PipeBarrier<PIPE_V>();
        for (int pass = 0; pass < 3; ++pass) {
            for (int64_t i = 0; i < rows; ++i) {
                const int64_t offset = base + i * stride;
                CopyIn1D(offset, n);
                if (pass == 0) {
                    Max(maxima, maxima, values, n);
                } else {
                    Sub(values, values, maxima, n);
                    PipeBarrier<PIPE_V>();
                    Exp(values, values, n);
                    PipeBarrier<PIPE_V>();
                    if (pass == 1) Add(sums, sums, values, n);
                    else {
                        Div(values, values, sums, n);
                        PipeBarrier<PIPE_V>();
                        CopyOut1D(offset, n);
                    }
                }
                PipeBarrier<PIPE_V>();
            }
        }
    }

    // Exchange adjacent float lanes to normalize many two-element rows per DMA.
    __aicore__ inline void PairedRows(int64_t rows)
    {
        constexpr int32_t tile = REDUCE_TMP_FLOATS;
        auto index = reduceTmp.template ReinterpretCast<int32_t>();
        for (int i = 0; i < 8; ++i) index.SetValue(i, (i ^ 1) * sizeof(float));
        Fence<HardEvent::S_V>();
        for (int width = 8; width < tile; width *= 2) {
            Adds(index[width], index, width * static_cast<int32_t>(sizeof(float)), width);
            PipeBarrier<PIPE_V>();
        }
        auto offsets = index.template ReinterpretCast<uint32_t>();
        auto other = values[tile];
        for (int64_t start = static_cast<int64_t>(GetBlockIdx()) * tile;
             start < 2 * rows; start += static_cast<int64_t>(GetBlockNum()) * tile) {
            const int count = 2 * rows - start < tile ? static_cast<int>(2 * rows - start) : tile;
            CopyIn1D(start, count);
            Gather(other, values, offsets, 0u, count);
            PipeBarrier<PIPE_V>();
            Max(other, other, values, count);
            PipeBarrier<PIPE_V>();
            Sub(values, values, other, count);
            PipeBarrier<PIPE_V>();
            Exp(values, values, count);
            PipeBarrier<PIPE_V>();
            Gather(other, values, offsets, 0u, count);
            PipeBarrier<PIPE_V>();
            Add(other, other, values, count);
            PipeBarrier<PIPE_V>();
            Div(values, values, other, count);
            PipeBarrier<PIPE_V>();
            CopyOut1D(start, count);
        }
    }

    // Each repeat reduces one padded row. Only the logical columns participate.
    template <bool findMax>
    __aicore__ inline void ShortReduce(int cols, int stride, int rows)
    {
        const int first = cols < 64 ? cols : 64;
        if constexpr (findMax) {
            WholeReduceMax(maxima, values, first, rows, 1, 1, stride / 8, ReduceOrder::ORDER_ONLY_VALUE);
        } else {
            WholeReduceSum(maxima, values, first, rows, 1, 1, stride / 8);
        }
        if (cols > 64) {
            if constexpr (findMax) {
                WholeReduceMax(sums, values[64], cols - 64, rows, 1, 1, stride / 8, ReduceOrder::ORDER_ONLY_VALUE);
                PipeBarrier<PIPE_V>();
                Max(maxima, maxima, sums, rows);
            } else {
                WholeReduceSum(sums, values[64], cols - 64, rows, 1, 1, stride / 8);
                PipeBarrier<PIPE_V>();
                Add(maxima, maxima, sums, rows);
            }
        }
        PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void ShortRows(int64_t totalRows, int cols)
    {
        constexpr int batch = 32;
        constexpr int capacity = batch * 128;
        const int stride = (cols + kBlockElems - 1) / kBlockElems * kBlockElems;
        auto broadcast = values[capacity];
        auto index = values[2 * capacity].template ReinterpretCast<int32_t>();
        Duplicate(index, 0, stride);
        PipeBarrier<PIPE_V>();
        for (int r = 1; r < batch; r *= 2) {
            Adds(index[r * stride], index, r * static_cast<int>(sizeof(float)), r * stride);
            PipeBarrier<PIPE_V>();
        }
        auto offsets = index.template ReinterpretCast<uint32_t>();
        for (int64_t start = static_cast<int64_t>(GetBlockIdx()) * batch;
             start < totalRows; start += static_cast<int64_t>(GetBlockNum()) * batch) {
            const int rows = totalRows - start < batch ? static_cast<int>(totalRows - start) : batch;
            const int count = rows * stride;
            DataCopyExtParams copy{static_cast<uint16_t>(rows), static_cast<uint32_t>(cols * sizeof(T)), 0, 0, 0};
            DataCopyPadExtParams<T> pad{};
            Fence<HardEvent::V_MTE2>();
            DataCopyPad(raw, input[start * cols], copy, pad);
            Fence<HardEvent::MTE2_V>();
            if constexpr (!kFloatInPlace) {
                Cast(values, raw, RoundMode::CAST_NONE, count);
                PipeBarrier<PIPE_V>();
            }
            ShortReduce<true>(cols, stride, rows);
            Gather(broadcast, maxima, offsets, 0u, count);
            PipeBarrier<PIPE_V>();
            Sub(values, values, broadcast, count);
            PipeBarrier<PIPE_V>();
            Exp(values, values, count);
            PipeBarrier<PIPE_V>();
            ShortReduce<false>(cols, stride, rows);
            Gather(broadcast, maxima, offsets, 0u, count);
            PipeBarrier<PIPE_V>();
            Div(values, values, broadcast, count);
            PipeBarrier<PIPE_V>();
            if constexpr (!kFloatInPlace) {
                Cast(raw, values, RoundMode::CAST_RINT, count);
                PipeBarrier<PIPE_V>();
            }
            Fence<HardEvent::V_MTE3>();
            DataCopyPad(output[start * cols], raw, copy);
            Fence<HardEvent::MTE3_MTE2>();
        }
    }

    // Reduce the rows of a resident strip. Doubling the resulting row back
    // through the buffer broadcasts each column's result to all its rows.
    template <bool findMax>
    __aicore__ inline void FoldRows(LocalTensor<float> scratch, int rows, int stride)
    {
        const int count = rows * stride;
        Adds(scratch, values, 0.0f, count);
        PipeBarrier<PIPE_V>();
        int active = rows;
        while (active > 1) {
            const int keep = (active + 1) / 2;
            const int pairs = (active - keep) * stride;
            if constexpr (findMax) Max(scratch, scratch, scratch[keep * stride], pairs);
            else Add(scratch, scratch, scratch[keep * stride], pairs);
            PipeBarrier<PIPE_V>();
            active = keep;
        }
    }

    __aicore__ inline void BroadcastRow(LocalTensor<float> scratch, int count, int stride)
    {
        for (int filled = stride; filled < count; filled *= 2) {
            const int remaining = count - filled;
            Adds(scratch[filled], scratch, 0.0f, filled < remaining ? filled : remaining);
            PipeBarrier<PIPE_V>();
        }
    }

    __aicore__ inline void ReadStrip(int64_t base, int rows, int64_t inner, int cols, int count)
    {
        const uint32_t bytes = static_cast<uint32_t>(cols * sizeof(T));
        const uint32_t gap = static_cast<uint32_t>((inner - cols) * sizeof(T));
        DataCopyExtParams read{static_cast<uint16_t>(rows), bytes, gap, 0, 0};
        DataCopyPadExtParams<T> pad{};
        Fence<HardEvent::V_MTE2>();
        DataCopyPad(raw, input[base], read, pad);
        Fence<HardEvent::MTE2_V>();
        if constexpr (!kFloatInPlace) {
            Cast(values, raw, RoundMode::CAST_NONE, count);
            PipeBarrier<PIPE_V>();
        }
    }

    __aicore__ inline void WriteStrip(int64_t base, int rows, int64_t inner, int cols, int count)
    {
        const uint32_t bytes = static_cast<uint32_t>(cols * sizeof(T));
        const uint32_t gap = static_cast<uint32_t>((inner - cols) * sizeof(T));
        if constexpr (!kFloatInPlace) {
            Cast(raw, values, RoundMode::CAST_RINT, count);
            PipeBarrier<PIPE_V>();
        }
        Fence<HardEvent::V_MTE3>();
        DataCopyExtParams write{static_cast<uint16_t>(rows), bytes, 0, gap, 0};
        DataCopyPad(output[base], raw, write);
        Fence<HardEvent::MTE3_MTE2>();
    }

    __aicore__ inline void ResidentColumns(int64_t base, int rows, int64_t inner, int cols,
                                          LocalTensor<float> scratch)
    {
        const int stride = (cols + kBlockElems - 1) / kBlockElems * kBlockElems;
        const int count = rows * stride;
        ReadStrip(base, rows, inner, cols, count);
        FoldRows<true>(scratch, rows, stride);
        BroadcastRow(scratch, count, stride);
        Sub(values, values, scratch, count);
        PipeBarrier<PIPE_V>();
        Exp(values, values, count);
        PipeBarrier<PIPE_V>();
        FoldRows<false>(scratch, rows, stride);
        BroadcastRow(scratch, count, stride);
        Div(values, values, scratch, count);
        PipeBarrier<PIPE_V>();
        WriteStrip(base, rows, inner, cols, count);
    }

    // A long axis spans multiple UB tiles. Maxima and sums are carried
    // across every tile before any normalized output is written.
    __aicore__ inline void StreamColumns(int64_t base, int64_t length, int64_t inner, int cols,
                                         LocalTensor<float> scratch)
    {
        const int stride = (cols + kBlockElems - 1) / kBlockElems * kBlockElems;
        const int tileRows = ROW_FLOATS / stride;
        Duplicate(maxima, NEG_INF, stride);
        Duplicate(sums, 0.0f, stride);
        PipeBarrier<PIPE_V>();
        for (int pass = 0; pass < 3; ++pass) {
            for (int64_t r = 0; r < length; r += tileRows) {
                const int rows = length - r < tileRows ? static_cast<int>(length - r) : tileRows;
                const int count = rows * stride;
                const int64_t offset = base + r * inner;
                ReadStrip(offset, rows, inner, cols, count);
                if (pass == 0) {
                    FoldRows<true>(scratch, rows, stride);
                    Max(maxima, maxima, scratch, stride);
                    PipeBarrier<PIPE_V>();
                    continue;
                }
                Adds(scratch, maxima, 0.0f, stride);
                PipeBarrier<PIPE_V>();
                BroadcastRow(scratch, count, stride);
                Sub(values, values, scratch, count);
                PipeBarrier<PIPE_V>();
                Exp(values, values, count);
                PipeBarrier<PIPE_V>();
                if (pass == 1) {
                    FoldRows<false>(scratch, rows, stride);
                    Add(sums, sums, scratch, stride);
                    PipeBarrier<PIPE_V>();
                } else {
                    Adds(scratch, sums, 0.0f, stride);
                    PipeBarrier<PIPE_V>();
                    BroadcastRow(scratch, count, stride);
                    Div(values, values, scratch, count);
                    PipeBarrier<PIPE_V>();
                    WriteStrip(offset, rows, inner, cols, count);
                }
            }
        }
    }

public:
    __aicore__ inline void Run(GM_ADDR x, GM_ADDR y, const SoftmaxTilingData& d)
    {
        if (d.axis == 0 || d.inner == 0 || d.outer == 0) return;
        input.SetGlobalBuffer((__gm__ T*)x);
        output.SetGlobalBuffer((__gm__ T*)y);
        pipe.InitBuffer(inputBuf, ROW_FLOATS * sizeof(T));
        pipe.InitBuffer(workBuf, kFloatInPlace ? 32 : ROW_FLOATS * sizeof(float));
        pipe.InitBuffer(maxBuf, COLUMN_TILE * sizeof(float));
        pipe.InitBuffer(sumBuf, COLUMN_TILE * sizeof(float));
        pipe.InitBuffer(tmpBuf, REDUCE_TMP_FLOATS * sizeof(float));
        raw = inputBuf.Get<T>();
        if constexpr (kFloatInPlace) {
            values = raw.template ReinterpretCast<float>();
        } else {
            values = workBuf.Get<float>();
        }
        maxima = maxBuf.Get<float>();
        sums = sumBuf.Get<float>();
        reduceTmp = tmpBuf.Get<float>();

        if (d.inner == 1 && d.axis == 2) {
            PairedRows(d.outer);
            return;
        }

        if (d.inner == 1 && d.axis > 0 && d.axis <= 128 && d.outer >= 32) {
            ShortRows(d.outer, static_cast<int>(d.axis));
            return;
        }

        if (d.columnTile > 0) {
            const bool resident = d.axis <= 1024;
            const int width = static_cast<int>(d.columnTile);
            const int64_t strips = (d.inner + width - 1) / width;
            pipe.InitBuffer(stripBuf, ROW_FLOATS * sizeof(float));
            auto scratch = stripBuf.Get<float>();
            for (int64_t task = GetBlockIdx(); task < d.outer * strips; task += GetBlockNum()) {
                const int64_t col = task % strips * width;
                const int cols = d.inner - col < width ? static_cast<int>(d.inner - col) : width;
                const int64_t base = task / strips * d.axis * d.inner + col;
                if (resident) ResidentColumns(base, static_cast<int>(d.axis), d.inner, cols, scratch);
                else StreamColumns(base, d.axis, d.inner, cols, scratch);
            }
            return;
        }

        const int64_t tiles = (d.inner + COLUMN_TILE - 1) / COLUMN_TILE;
        const int64_t tasks = d.outer * tiles;
        for (int64_t task = GetBlockIdx(); task < tasks; task += GetBlockNum()) {
            const int64_t col = task % tiles * COLUMN_TILE;
            const int64_t base = task / tiles * d.axis * d.inner + col;
            if (d.inner == 1) {
                Row(base, d.axis);
            } else {
                const int64_t left = d.inner - col;
                Columns(base, d.axis, d.inner, static_cast<int32_t>(left < COLUMN_TILE ? left : COLUMN_TILE));
            }
        }
    }
};
} // namespace NsSoftmax
