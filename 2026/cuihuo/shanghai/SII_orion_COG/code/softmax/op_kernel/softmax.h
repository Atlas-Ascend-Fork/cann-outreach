/*!
 * \file softmax.h
 * \brief Softmax 算子 kernel 类定义
 *
 * 逻辑视图: 输入 x 视为 [outer, reduce, inner], 沿 reduce 轴做 softmax:
 *   y = exp(x - max) / sum(exp(x - max))
 * 分为两种处理模式:
 *   mode 0: inner == 1, 每个归约切片在 GM 中连续, 按行处理
 *   mode 1: inner > 1, 归约轴内部跨步, 按 (outer, innerBlock) 任务处理
 * 所有 dtype 统一升到 float32 计算, 输出时再转回原 dtype。
 */

#ifndef SOFTMAX_H
#define SOFTMAX_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "softmax_tiling_data.h"
#include "softmax_tiling_key.h"

namespace NsSoftmax {

using namespace AscendC;

constexpr int64_t BLOCK_BYTES = 32;

__aicore__ inline int64_t AlignUpI64(int64_t value, int64_t align)
{
    return (value + align - 1) / align * align;
}

__aicore__ inline float NegInfinity()
{
    union {
        uint32_t u;
        float f;
    } v;
    v.u = 0xFF800000u;
    return v.f;
}

template <typename T>
class Softmax {
public:
    __aicore__ inline Softmax() {}

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, const SoftmaxTilingData* tilingData);
    __aicore__ inline void Process();

private:
    __aicore__ inline void ProcessLastAxis();
    __aicore__ inline void ProcessInnerAxis();

    // GM -> UB: 每行 width 个元素, GM 行距 gmRowStride, UB 行距 dstRowStride
    __aicore__ inline void CopyInRows(const LocalTensor<T>& dst, int64_t gmElemOffset, int64_t rows, int64_t width,
                                      int64_t gmRowStride, int64_t dstRowStride);
    // UB -> GM: 与 CopyInRows 对称
    __aicore__ inline void CopyOutRows(const LocalTensor<T>& src, int64_t gmElemOffset, int64_t rows, int64_t width,
                                       int64_t gmRowStride, int64_t srcRowStride);
    // mode 1: 搬入一个 [rows, curInner] tile 并转成 float
    __aicore__ inline void LoadTile(int64_t gmElemOffset, int64_t rows, int64_t curInner, LocalTensor<T>& xT,
                                    LocalTensor<float>& xF);

private:
    TPipe pipe_;
    TQue<QuePosition::VECIN, 1> inQue_;
    TQue<QuePosition::VECOUT, 1> outQue_;
    TBuf<TPosition::VECCALC> calcBuf_;
    TBuf<TPosition::VECCALC> accBuf_;
    TBuf<TPosition::VECCALC> tmpBuf_;

    GlobalTensor<T> xGm_;
    GlobalTensor<T> yGm_;
    const SoftmaxTilingData* t_ = nullptr;
    int64_t blockIdx_ = 0;
    int64_t padStrideT_ = 0;   // mode 0: T 元素在 UB 中的行距
    int64_t padReduceF_ = 0;   // mode 0: float 元素在 UB 中的行距
    TEventID vToS_ = 0;
};

template <typename T>
__aicore__ inline void Softmax<T>::Init(GM_ADDR x, GM_ADDR y, const SoftmaxTilingData* tilingData)
{
    t_ = tilingData;
    blockIdx_ = static_cast<int64_t>(GetBlockIdx());
    xGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x));
    yGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(y));
    vToS_ = pipe_.AllocEventID<HardEvent::V_S>();

    constexpr int64_t tSize = static_cast<int64_t>(sizeof(T));
    constexpr bool isFloat = IsSameType<T, float>::value;

    if (t_->mode == 0) {
        padStrideT_ = AlignUpI64(t_->reduce, BLOCK_BYTES / tSize);
        padReduceF_ = AlignUpI64(t_->reduce, BLOCK_BYTES / 4);
        int64_t rowsPerTile = t_->rowsPerTile;
        int64_t tBytes = rowsPerTile * padStrideT_ * tSize;
        pipe_.InitBuffer(inQue_, 1, static_cast<uint32_t>(tBytes));
        pipe_.InitBuffer(outQue_, 1, static_cast<uint32_t>(tBytes));
        if constexpr (!isFloat) {
            int64_t calcBytes = rowsPerTile * padReduceF_ * 4;
            pipe_.InitBuffer(calcBuf_, static_cast<uint32_t>(calcBytes));
        }
        pipe_.InitBuffer(accBuf_, 64);
        pipe_.InitBuffer(tmpBuf_, 8192);
    } else {
        int64_t innerBlock = t_->innerBlock;
        int64_t tBytes = t_->reduceChunk * innerBlock * tSize;
        pipe_.InitBuffer(inQue_, 1, static_cast<uint32_t>(tBytes));
        pipe_.InitBuffer(outQue_, 1, static_cast<uint32_t>(tBytes));
        if constexpr (!isFloat) {
            int64_t calcBytes = t_->reduceChunk * innerBlock * 4;
            pipe_.InitBuffer(calcBuf_, static_cast<uint32_t>(calcBytes));
        }
        pipe_.InitBuffer(accBuf_, static_cast<uint32_t>(2 * AlignUpI64(innerBlock, BLOCK_BYTES / 4) * 4));
        pipe_.InitBuffer(tmpBuf_, 32);
    }
}

template <typename T>
__aicore__ inline void Softmax<T>::Process()
{
    if (t_->mode == 0) {
        ProcessLastAxis();
    } else {
        ProcessInnerAxis();
    }
}

template <typename T>
__aicore__ inline void Softmax<T>::CopyInRows(const LocalTensor<T>& dst, int64_t gmElemOffset, int64_t rows,
                                              int64_t width, int64_t gmRowStride, int64_t dstRowStride)
{
    DataCopyPadExtParams<T> pad{false, 0, 0, 0};
    if (width == gmRowStride && width == dstRowStride) {
        DataCopyExtParams p;
        p.blockCount = 1;
        p.blockLen = static_cast<uint32_t>(rows * width * sizeof(T));
        p.srcStride = 0;
        p.dstStride = 0;
        p.rsv = 0;
        DataCopyPad(dst, xGm_[gmElemOffset], p, pad);
    } else if (dstRowStride == width) {
        DataCopyExtParams p;
        p.blockCount = static_cast<uint16_t>(rows);
        p.blockLen = static_cast<uint32_t>(width * sizeof(T));
        p.srcStride = static_cast<uint32_t>((gmRowStride - width) * sizeof(T));
        p.dstStride = 0;
        p.rsv = 0;
        DataCopyPad(dst, xGm_[gmElemOffset], p, pad);
    } else {
        for (int64_t r = 0; r < rows; ++r) {
            DataCopyExtParams p;
            p.blockCount = 1;
            p.blockLen = static_cast<uint32_t>(width * sizeof(T));
            p.srcStride = 0;
            p.dstStride = 0;
            p.rsv = 0;
            DataCopyPad(dst[r * dstRowStride], xGm_[gmElemOffset + r * gmRowStride], p, pad);
        }
    }
}

template <typename T>
__aicore__ inline void Softmax<T>::CopyOutRows(const LocalTensor<T>& src, int64_t gmElemOffset, int64_t rows,
                                               int64_t width, int64_t gmRowStride, int64_t srcRowStride)
{
    if (width == gmRowStride && width == srcRowStride) {
        DataCopyExtParams p;
        p.blockCount = 1;
        p.blockLen = static_cast<uint32_t>(rows * width * sizeof(T));
        p.srcStride = 0;
        p.dstStride = 0;
        p.rsv = 0;
        DataCopyPad(yGm_[gmElemOffset], src, p);
    } else if (srcRowStride == width) {
        DataCopyExtParams p;
        p.blockCount = static_cast<uint16_t>(rows);
        p.blockLen = static_cast<uint32_t>(width * sizeof(T));
        p.srcStride = 0;
        p.dstStride = static_cast<uint32_t>((gmRowStride - width) * sizeof(T));
        p.rsv = 0;
        DataCopyPad(yGm_[gmElemOffset], src, p);
    } else {
        for (int64_t r = 0; r < rows; ++r) {
            DataCopyExtParams p;
            p.blockCount = 1;
            p.blockLen = static_cast<uint32_t>(width * sizeof(T));
            p.srcStride = 0;
            p.dstStride = 0;
            p.rsv = 0;
            DataCopyPad(yGm_[gmElemOffset + r * gmRowStride], src[r * srcRowStride], p);
        }
    }
}

template <typename T>
__aicore__ inline void Softmax<T>::LoadTile(int64_t gmElemOffset, int64_t rows, int64_t curInner,
                                            LocalTensor<T>& xT, LocalTensor<float>& xF)
{
    xT = inQue_.AllocTensor<T>();
    CopyInRows(xT, gmElemOffset, rows, curInner, t_->inner, t_->innerBlock);
    inQue_.EnQue(xT);
    xT = inQue_.DeQue<T>();

    if constexpr (IsSameType<T, float>::value) {
        xF = xT;
    } else {
        LocalTensor<float> calc = calcBuf_.Get<float>();
        if (curInner == t_->innerBlock) {
            Cast(calc, xT, RoundMode::CAST_NONE, static_cast<uint32_t>(rows * t_->innerBlock));
        } else {
            for (int64_t r = 0; r < rows; ++r) {
                Cast(calc[r * t_->innerBlock], xT[r * t_->innerBlock], RoundMode::CAST_NONE,
                     static_cast<uint32_t>(curInner));
            }
        }
        xF = calc;
    }
}

template <typename T>
__aicore__ inline void Softmax<T>::ProcessLastAxis()
{
    const int64_t reduce = t_->reduce;
    const int64_t rowsPerTile = t_->rowsPerTile;
    int64_t rowBegin = blockIdx_ * t_->rowsPerCore;
    int64_t rowEnd = rowBegin + t_->rowsPerCore;
    if (rowEnd > t_->outer) {
        rowEnd = t_->outer;
    }
    constexpr bool isFloat = IsSameType<T, float>::value;
    LocalTensor<float> scalar = accBuf_.Get<float>();
    LocalTensor<float> tmp = tmpBuf_.Get<float>();

    for (int64_t base = rowBegin; base < rowEnd; base += rowsPerTile) {
        int64_t rows = rowEnd - base;
        if (rows > rowsPerTile) {
            rows = rowsPerTile;
        }
        LocalTensor<T> in = inQue_.AllocTensor<T>();
        CopyInRows(in, base * reduce, rows, reduce, reduce, padStrideT_);
        inQue_.EnQue(in);
        LocalTensor<T> xT = inQue_.DeQue<T>();

        LocalTensor<T> out = outQue_.AllocTensor<T>();
        for (int64_t r = 0; r < rows; ++r) {
            LocalTensor<float> row;
            if constexpr (isFloat) {
                row = xT[r * padStrideT_];
            } else {
                LocalTensor<float> calc = calcBuf_.Get<float>();
                row = calc[r * padReduceF_];
                Cast(row, xT[r * padStrideT_], RoundMode::CAST_NONE, static_cast<uint32_t>(reduce));
            }

            ReduceMax(scalar[0], row, tmp, static_cast<int32_t>(reduce));
            SetFlag<HardEvent::V_S>(vToS_);
            WaitFlag<HardEvent::V_S>(vToS_);
            float maxVal = scalar.GetValue(0);

            Adds(row, row, -maxVal, static_cast<int32_t>(reduce));
            Exp(row, row, static_cast<int32_t>(reduce));

            ReduceSum(scalar[8], row, tmp, static_cast<int32_t>(reduce));
            SetFlag<HardEvent::V_S>(vToS_);
            WaitFlag<HardEvent::V_S>(vToS_);
            float sumVal = scalar.GetValue(8);

            Muls(row, row, 1.0f / sumVal, static_cast<int32_t>(reduce));

            if constexpr (isFloat) {
                Adds(out[r * padStrideT_], row, 0.0f, static_cast<int32_t>(reduce));
            } else if constexpr (IsSameType<T, bfloat16_t>::value) {
                Cast(out[r * padStrideT_], row, RoundMode::CAST_RINT, static_cast<uint32_t>(reduce));
            } else {
                Cast(out[r * padStrideT_], row, RoundMode::CAST_NONE, static_cast<uint32_t>(reduce));
            }
        }
        inQue_.FreeTensor(xT);

        outQue_.EnQue(out);
        LocalTensor<T> yT = outQue_.DeQue<T>();
        CopyOutRows(yT, base * reduce, rows, reduce, reduce, padStrideT_);
        outQue_.FreeTensor(yT);
    }
}

template <typename T>
__aicore__ inline void Softmax<T>::ProcessInnerAxis()
{
    const int64_t reduce = t_->reduce;
    const int64_t inner = t_->inner;
    const int64_t innerBlock = t_->innerBlock;
    const int64_t reduceChunk = t_->reduceChunk;
    const int64_t chunks = (inner + innerBlock - 1) / innerBlock;
    constexpr bool isFloat = IsSameType<T, float>::value;

    int64_t taskBegin = blockIdx_ * t_->tasksPerCore;
    int64_t taskEnd = taskBegin + t_->tasksPerCore;
    if (taskEnd > t_->totalTasks) {
        taskEnd = t_->totalTasks;
    }

    LocalTensor<float> acc = accBuf_.Get<float>();
    const int64_t accStride = AlignUpI64(innerBlock, BLOCK_BYTES / 4);
    LocalTensor<float> maxAcc = acc[0];
    LocalTensor<float> sumAcc = acc[accStride];

    for (int64_t tid = taskBegin; tid < taskEnd; ++tid) {
        int64_t outerIdx = tid / chunks;
        int64_t chunkIdx = tid - outerIdx * chunks;
        int64_t innerOffset = chunkIdx * innerBlock;
        int64_t curInner = inner - innerOffset;
        if (curInner > innerBlock) {
            curInner = innerBlock;
        }
        int64_t gmBase = outerIdx * reduce * inner + innerOffset;

        // pass 1: 逐 lane 求最大值
        Duplicate(maxAcc, NegInfinity(), static_cast<int32_t>(innerBlock));
        for (int64_t rowBase = 0; rowBase < reduce; rowBase += reduceChunk) {
            int64_t rows = reduce - rowBase;
            if (rows > reduceChunk) {
                rows = reduceChunk;
            }
            LocalTensor<T> xT;
            LocalTensor<float> xF;
            LoadTile(gmBase + rowBase * inner, rows, curInner, xT, xF);
            for (int64_t r = 0; r < rows; ++r) {
                Max(maxAcc, maxAcc, xF[r * innerBlock], static_cast<int32_t>(curInner));
            }
            inQue_.FreeTensor(xT);
        }

        // pass 2: 逐 lane 求 exp(x - max) 之和
        Duplicate(sumAcc, 0.0f, static_cast<int32_t>(innerBlock));
        for (int64_t rowBase = 0; rowBase < reduce; rowBase += reduceChunk) {
            int64_t rows = reduce - rowBase;
            if (rows > reduceChunk) {
                rows = reduceChunk;
            }
            LocalTensor<T> xT;
            LocalTensor<float> xF;
            LoadTile(gmBase + rowBase * inner, rows, curInner, xT, xF);
            for (int64_t r = 0; r < rows; ++r) {
                LocalTensor<float> row = xF[r * innerBlock];
                Sub(row, row, maxAcc, static_cast<int32_t>(curInner));
                Exp(row, row, static_cast<int32_t>(curInner));
                Add(sumAcc, sumAcc, row, static_cast<int32_t>(curInner));
            }
            inQue_.FreeTensor(xT);
        }

        // pass 3: 归一化并写回
        for (int64_t rowBase = 0; rowBase < reduce; rowBase += reduceChunk) {
            int64_t rows = reduce - rowBase;
            if (rows > reduceChunk) {
                rows = reduceChunk;
            }
            LocalTensor<T> xT;
            LocalTensor<float> xF;
            LoadTile(gmBase + rowBase * inner, rows, curInner, xT, xF);
            LocalTensor<T> out = outQue_.AllocTensor<T>();
            for (int64_t r = 0; r < rows; ++r) {
                LocalTensor<float> row = xF[r * innerBlock];
                Sub(row, row, maxAcc, static_cast<int32_t>(curInner));
                Exp(row, row, static_cast<int32_t>(curInner));
                Div(row, row, sumAcc, static_cast<int32_t>(curInner));
                if constexpr (isFloat) {
                    Adds(out[r * innerBlock], row, 0.0f, static_cast<int32_t>(curInner));
                } else if constexpr (IsSameType<T, bfloat16_t>::value) {
                    Cast(out[r * innerBlock], row, RoundMode::CAST_RINT, static_cast<uint32_t>(curInner));
                } else {
                    Cast(out[r * innerBlock], row, RoundMode::CAST_NONE, static_cast<uint32_t>(curInner));
                }
            }
            outQue_.EnQue(out);
            inQue_.FreeTensor(xT);
            LocalTensor<T> yT = outQue_.DeQue<T>();
            CopyOutRows(yT, gmBase + rowBase * inner, rows, curInner, inner, innerBlock);
            outQue_.FreeTensor(yT);
        }
    }
}

} // namespace NsSoftmax
#endif // SOFTMAX_H
