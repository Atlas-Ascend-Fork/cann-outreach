/*!
 * \file softmax.cpp
 * \brief Softmax 算子 kernel 入口（自包含实现）
 *
 * 本文件内联完整的 kernel 类，不依赖 softmax.h，避免构建树中 softmax.h 不同步
 * 导致的编译失败。算法与 softmax.h 中的设计一致：
 *   将输入视为 [outer, axisLen, inner]，把 (outer, inner) 展平为若干独立归约切片，
 *   每个切片沿 axisLen 做稳定 softmax（减最大值）。
 *   - inner == 1：切片在 GM 上连续，按 tileLen 分片做三趟（max / exp-sum / 归一化）。
 *   - inner  > 1：按列块 (innerBlock) 处理，逐 axis 载入连续列块并用向量累加器跨 axis 归约。
 * 特殊值行为由 x - max(x) 的重整自然得到，与 torch.nn.functional.softmax 一致。
 */

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "softmax_tiling_data.h"
#include "softmax_tiling_key.h"

namespace NsSoftmax {

using namespace AscendC;

constexpr int32_t BUFFER_NUM = 2;

template <typename T>
class Softmax {
public:
    __aicore__ inline Softmax(){};

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, const SoftmaxTilingData* tilingData);
    __aicore__ inline void Process();

private:
    __aicore__ inline void ProcessRow(int64_t o);
    __aicore__ inline void ProcessColumns(int64_t o, int64_t i0, int64_t ib);

    __aicore__ inline void LoadCastToFloat(int64_t offset, int64_t num);
    __aicore__ inline float TileMax(int64_t offset, int64_t num);
    __aicore__ inline float TileExpSum(int64_t offset, int64_t num, float maxVal);
    __aicore__ inline void WriteTile(int64_t offset, int64_t num, float maxVal, float invSum);

    __aicore__ inline void CastToFloat(const LocalTensor<float>& dst, const LocalTensor<T>& src, int64_t num);
    __aicore__ inline void CastFromFloat(const LocalTensor<T>& dst, const LocalTensor<float>& src, int64_t num);
    __aicore__ inline void StoreChunk(int64_t offset, int64_t num);

private:
    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueueX;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outputQueueY;

    TBuf<TPosition::VECCALC> castBuf_;    // float 工作区：连续模式=tileLen，列模式=innerBlock
    TBuf<TPosition::VECCALC> reduceBuf_;  // 连续模式规约临时缓冲
    TBuf<TPosition::VECCALC> scalarBuf_;  // 连续模式标量输出
    TBuf<TPosition::VECCALC> colMaxBuf_;  // 列模式：逐列最大值累加器
    TBuf<TPosition::VECCALC> colSumBuf_;  // 列模式：逐列 exp 和累加器

    GlobalTensor<T> inputGMX;
    GlobalTensor<T> outputGMY;

    int64_t totalNum_ = 0;
    int64_t outer_ = 1;
    int64_t axisLen_ = 1;
    int64_t inner_ = 1;
    int64_t innerBlock_ = 1;
    int64_t blocksPerInner_ = 1;
    int64_t totalGroups_ = 1;
    int64_t groupsPerCore_ = 1;
    int64_t tileLen_ = 1;
};

template <typename T>
__aicore__ inline void Softmax<T>::Init(GM_ADDR x, GM_ADDR y, const SoftmaxTilingData* tilingData)
{
    inputGMX.SetGlobalBuffer((__gm__ T*)x, tilingData->totalNum);
    outputGMY.SetGlobalBuffer((__gm__ T*)y, tilingData->totalNum);

    totalNum_ = tilingData->totalNum;
    outer_ = tilingData->outer;
    axisLen_ = tilingData->axisLen;
    inner_ = tilingData->inner;
    innerBlock_ = tilingData->innerBlock;
    blocksPerInner_ = tilingData->blocksPerInner;
    totalGroups_ = tilingData->totalGroups;
    groupsPerCore_ = tilingData->groupsPerCore;
    tileLen_ = tilingData->tileLen;

    if (axisLen_ <= 0) {
        axisLen_ = 1;
    }
    if (inner_ <= 0) {
        inner_ = 1;
    }
    if (innerBlock_ <= 0) {
        innerBlock_ = 1;
    }
    if (blocksPerInner_ <= 0) {
        blocksPerInner_ = 1;
    }
    if (totalGroups_ <= 0) {
        totalGroups_ = 1;
    }
    if (groupsPerCore_ <= 0) {
        groupsPerCore_ = 1;
    }
    if (tileLen_ <= 0) {
        tileLen_ = 1;
    }

    if (inner_ == 1) {
        pipe.InitBuffer(inputQueueX, BUFFER_NUM, tileLen_ * sizeof(T));
        pipe.InitBuffer(outputQueueY, BUFFER_NUM, tileLen_ * sizeof(T));
        pipe.InitBuffer(castBuf_, tileLen_ * sizeof(float));
        pipe.InitBuffer(reduceBuf_, tileLen_ * sizeof(float));
        pipe.InitBuffer(scalarBuf_, 32 * sizeof(float));
    } else {
        pipe.InitBuffer(inputQueueX, BUFFER_NUM, innerBlock_ * sizeof(T));
        pipe.InitBuffer(outputQueueY, BUFFER_NUM, innerBlock_ * sizeof(T));
        pipe.InitBuffer(castBuf_, innerBlock_ * sizeof(float));
        pipe.InitBuffer(colMaxBuf_, innerBlock_ * sizeof(float));
        pipe.InitBuffer(colSumBuf_, innerBlock_ * sizeof(float));
    }
}

template <typename T>
__aicore__ inline void Softmax<T>::CastToFloat(const LocalTensor<float>& dst, const LocalTensor<T>& src, int64_t num)
{
    if constexpr (sizeof(T) == sizeof(float)) {
        Adds(dst, src, 0.0f, static_cast<int32_t>(num));
    } else {
        Cast(dst, src, RoundMode::CAST_NONE, static_cast<uint32_t>(num));
    }
}

template <typename T>
__aicore__ inline void Softmax<T>::CastFromFloat(const LocalTensor<T>& dst, const LocalTensor<float>& src, int64_t num)
{
    if constexpr (sizeof(T) == sizeof(float)) {
        Adds(dst, src, 0.0f, static_cast<int32_t>(num));
    } else {
        Cast(dst, src, RoundMode::CAST_RINT, static_cast<uint32_t>(num));
    }
}

template <typename T>
__aicore__ inline void Softmax<T>::LoadCastToFloat(int64_t offset, int64_t num)
{
    LocalTensor<T> xLocal = inputQueueX.AllocTensor<T>();
    DataCopyPad(xLocal, inputGMX[offset],
                DataCopyExtParams(1, static_cast<uint32_t>(num * sizeof(T)), 0, 0, 0),
                DataCopyPadExtParams<T>());
    inputQueueX.EnQue(xLocal);
    LocalTensor<T> xIn = inputQueueX.DeQue<T>();
    LocalTensor<float> castLocal = castBuf_.Get<float>();
    CastToFloat(castLocal, xIn, num);
    inputQueueX.FreeTensor(xIn);
}

template <typename T>
__aicore__ inline float Softmax<T>::TileMax(int64_t offset, int64_t num)
{
    LoadCastToFloat(offset, num);
    LocalTensor<float> castLocal = castBuf_.Get<float>();
    LocalTensor<float> reduceLocal = reduceBuf_.Get<float>();
    LocalTensor<float> scalarLocal = scalarBuf_.Get<float>();
    ReduceMax<float>(scalarLocal, castLocal, reduceLocal, static_cast<int32_t>(num));
    return scalarLocal.GetValue(0);
}

template <typename T>
__aicore__ inline float Softmax<T>::TileExpSum(int64_t offset, int64_t num, float maxVal)
{
    LoadCastToFloat(offset, num);
    LocalTensor<float> castLocal = castBuf_.Get<float>();
    Adds(castLocal, castLocal, -maxVal, static_cast<int32_t>(num));
    Exp(castLocal, castLocal, static_cast<int32_t>(num));

    LocalTensor<float> reduceLocal = reduceBuf_.Get<float>();
    LocalTensor<float> scalarLocal = scalarBuf_.Get<float>();
    ReduceSum<float>(scalarLocal, castLocal, reduceLocal, static_cast<int32_t>(num));
    return scalarLocal.GetValue(0);
}

template <typename T>
__aicore__ inline void Softmax<T>::StoreChunk(int64_t offset, int64_t num)
{
    LocalTensor<T> yLocal = outputQueueY.DeQue<T>();
    DataCopyPad(outputGMY[offset], yLocal, DataCopyExtParams(1, static_cast<uint32_t>(num * sizeof(T)), 0, 0, 0));
    outputQueueY.FreeTensor(yLocal);
}

template <typename T>
__aicore__ inline void Softmax<T>::WriteTile(int64_t offset, int64_t num, float maxVal, float invSum)
{
    LoadCastToFloat(offset, num);
    LocalTensor<float> castLocal = castBuf_.Get<float>();
    Adds(castLocal, castLocal, -maxVal, static_cast<int32_t>(num));
    Exp(castLocal, castLocal, static_cast<int32_t>(num));
    Muls(castLocal, castLocal, invSum, static_cast<int32_t>(num));

    LocalTensor<T> yLocal = outputQueueY.AllocTensor<T>();
    CastFromFloat(yLocal, castLocal, num);
    outputQueueY.EnQue(yLocal);
    StoreChunk(offset, num);
}

template <typename T>
__aicore__ inline void Softmax<T>::ProcessRow(int64_t o)
{
    int64_t base = o * axisLen_;

    float rowMax = 0.0f;
    bool first = true;
    for (int64_t offset = 0; offset < axisLen_; offset += tileLen_) {
        int64_t num = axisLen_ - offset;
        if (num > tileLen_) {
            num = tileLen_;
        }
        float tileMax = TileMax(base + offset, num);
        if (first) {
            rowMax = tileMax;
            first = false;
        } else if (tileMax > rowMax) {
            rowMax = tileMax;
        }
    }

    float rowSum = 0.0f;
    for (int64_t offset = 0; offset < axisLen_; offset += tileLen_) {
        int64_t num = axisLen_ - offset;
        if (num > tileLen_) {
            num = tileLen_;
        }
        rowSum += TileExpSum(base + offset, num, rowMax);
    }
    float invSum = (rowSum != 0.0f) ? (1.0f / rowSum) : 0.0f;

    for (int64_t offset = 0; offset < axisLen_; offset += tileLen_) {
        int64_t num = axisLen_ - offset;
        if (num > tileLen_) {
            num = tileLen_;
        }
        WriteTile(base + offset, num, rowMax, invSum);
    }
}

template <typename T>
__aicore__ inline void Softmax<T>::ProcessColumns(int64_t o, int64_t i0, int64_t ib)
{
    LocalTensor<float> rowF = castBuf_.Get<float>();
    LocalTensor<float> colMax = colMaxBuf_.Get<float>();
    LocalTensor<float> colSum = colSumBuf_.Get<float>();
    int64_t baseO = o * (axisLen_ * inner_);
    int64_t stride = inner_;

    // 第一趟：逐列最大值
    for (int64_t a = 0; a < axisLen_; ++a) {
        LoadCastToFloat(baseO + a * stride + i0, ib);
        if (a == 0) {
            Adds(colMax, rowF, 0.0f, static_cast<int32_t>(ib));
        } else {
            Max(colMax, colMax, rowF, static_cast<int32_t>(ib));
        }
    }

    // 第二趟：逐列 exp(x - max) 之和
    for (int64_t a = 0; a < axisLen_; ++a) {
        LoadCastToFloat(baseO + a * stride + i0, ib);
        Sub(rowF, rowF, colMax, static_cast<int32_t>(ib));
        Exp(rowF, rowF, static_cast<int32_t>(ib));
        if (a == 0) {
            Adds(colSum, rowF, 0.0f, static_cast<int32_t>(ib));
        } else {
            Add(colSum, colSum, rowF, static_cast<int32_t>(ib));
        }
    }

    // 第三趟：归一化并写回
    for (int64_t a = 0; a < axisLen_; ++a) {
        int64_t offset = baseO + a * stride + i0;
        LoadCastToFloat(offset, ib);
        Sub(rowF, rowF, colMax, static_cast<int32_t>(ib));
        Exp(rowF, rowF, static_cast<int32_t>(ib));
        Div(rowF, rowF, colSum, static_cast<int32_t>(ib));

        LocalTensor<T> yLocal = outputQueueY.AllocTensor<T>();
        CastFromFloat(yLocal, rowF, ib);
        outputQueueY.EnQue(yLocal);
        StoreChunk(offset, ib);
    }
}

template <typename T>
__aicore__ inline void Softmax<T>::Process()
{
    int64_t groupStart = AscendC::GetBlockIdx() * groupsPerCore_;
    if (groupStart >= totalGroups_) {
        return;
    }
    int64_t groupEnd = groupStart + groupsPerCore_;
    if (groupEnd > totalGroups_) {
        groupEnd = totalGroups_;
    }

    if (inner_ == 1) {
        for (int64_t g = groupStart; g < groupEnd; ++g) {
            ProcessRow(g);
        }
    } else {
        for (int64_t g = groupStart; g < groupEnd; ++g) {
            int64_t o = g / blocksPerInner_;
            int64_t blk = g % blocksPerInner_;
            int64_t i0 = blk * innerBlock_;
            int64_t ib = inner_ - i0;
            if (ib > innerBlock_) {
                ib = innerBlock_;
            }
            ProcessColumns(o, i0, ib);
        }
    }
}

} // namespace NsSoftmax

enum class SoftmaxTilingKey : uint32_t
{
    TILING_KEY_SOFTMAX_MODE_0 = 0,
    TILING_KEY_SOFTMAX_MODE_1 = 1,
};

template <uint32_t schMode>
__global__ __aicore__ void softmax(GM_ADDR x, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(SoftmaxTilingData);
    GET_TILING_DATA_WITH_STRUCT(SoftmaxTilingData, tilingData, tiling);
    // 按 tiling 中的运行时类型选择实例，统一走同一份算法：
    //   0=float16, 1=float32, 2=bfloat16
    if (tilingData.dtypeSel == 0) {
        NsSoftmax::Softmax<half> op;
        op.Init(x, y, &tilingData);
        op.Process();
    } else if (tilingData.dtypeSel == 1) {
        NsSoftmax::Softmax<float> op;
        op.Init(x, y, &tilingData);
        op.Process();
    } else {
        NsSoftmax::Softmax<bfloat16_t> op;
        op.Init(x, y, &tilingData);
        op.Process();
    }
}
