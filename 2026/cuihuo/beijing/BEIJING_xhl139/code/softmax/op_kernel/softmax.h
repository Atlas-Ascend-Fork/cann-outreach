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
constexpr int64_t SOFTMAX_UB_BLOCK = 32;
constexpr int64_t SOFTMAX_REPEAT_ELEMS = 64;

template <typename U>
struct SoftmaxIsFloat {
    static constexpr bool value = false;
};

template <>
struct SoftmaxIsFloat<float> {
    static constexpr bool value = true;
};

template <typename T>
class Softmax {
public:
    __aicore__ inline Softmax(){};

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, const SoftmaxTilingData* tilingData);
    __aicore__ inline void Process();

private:
    __aicore__ inline void CopyIn(int64_t sliceIdx);
    __aicore__ inline void CopyOut(int64_t sliceIdx);
    __aicore__ inline void Compute();
    __aicore__ inline void ComputeStrided(int64_t sliceIdx);
    __aicore__ inline void SoftmaxVector(const LocalTensor<float>& f, const LocalTensor<float>& tmp,
                                         const LocalTensor<float>& maxLocal, const LocalTensor<float>& sumLocal);
    template <AscendC::HardEvent event>
    __aicore__ inline void SyncEvent();

private:
    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueueX;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outputQueueY;
    TBuf<TPosition::VECCALC> floatBuf_;
    TBuf<TPosition::VECCALC> tmpBuf_;
    TBuf<TPosition::VECCALC> maxBuf_;
    TBuf<TPosition::VECCALC> sumBuf_;
    TBuf<TPosition::VECCALC> mixBuf_;

    GlobalTensor<T> inputGMX;
    GlobalTensor<T> outputGMY;

    int64_t totalNum_ = 0;
    int64_t numSlices_ = 0;
    int64_t axis_ = 0;
    int64_t inner_ = 1;
    int64_t blockLength_ = 0;
    int64_t ubLength_ = 0;
};

__aicore__ inline int64_t SoftmaxAlignUp(int64_t value, int64_t align)
{
    return (value + align - 1) / align * align;
}

template <typename T>
__aicore__ inline void Softmax<T>::Init(GM_ADDR x, GM_ADDR y, const SoftmaxTilingData* tilingData)
{
    totalNum_ = tilingData->totalNum;
    numSlices_ = tilingData->numSlices;
    axis_ = tilingData->ubFactor;
    inner_ = tilingData->inner > 0 ? tilingData->inner : 1;
    blockLength_ = tilingData->blockFactor > 0 ? tilingData->blockFactor : 1;
    ubLength_ = axis_;

    inputGMX.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x), totalNum_);
    outputGMY.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(y), totalNum_);

    int64_t tBytes = SoftmaxAlignUp(axis_ * static_cast<int64_t>(sizeof(T)), SOFTMAX_UB_BLOCK);
    int64_t fBytes = SoftmaxAlignUp(axis_ * static_cast<int64_t>(sizeof(float)), SOFTMAX_UB_BLOCK);
    int64_t redRepeats = (axis_ + SOFTMAX_REPEAT_ELEMS - 1) / SOFTMAX_REPEAT_ELEMS;
    int64_t tmpElems = SoftmaxAlignUp(redRepeats * 2 + 8, 8);
    int64_t tmpBytes = tmpElems * static_cast<int64_t>(sizeof(float)) + 256;

    if (inner_ == 1) {
        pipe.InitBuffer(inputQueueX, BUFFER_NUM, tBytes);
        pipe.InitBuffer(outputQueueY, BUFFER_NUM, tBytes);
    } else {
        pipe.InitBuffer(mixBuf_, tBytes);
    }
    if constexpr (!SoftmaxIsFloat<T>::value) {
        pipe.InitBuffer(floatBuf_, fBytes);
    }
    pipe.InitBuffer(tmpBuf_, tmpBytes);
    pipe.InitBuffer(maxBuf_, SOFTMAX_UB_BLOCK);
    pipe.InitBuffer(sumBuf_, SOFTMAX_UB_BLOCK);
}

template <typename T>
template <AscendC::HardEvent event>
__aicore__ inline void Softmax<T>::SyncEvent()
{
    const AscendC::TEventID id = pipe.FetchEventID(event);
    AscendC::SetFlag<event>(id);
    AscendC::WaitFlag<event>(id);
}

template <typename T>
__aicore__ inline void Softmax<T>::CopyIn(int64_t sliceIdx)
{
    LocalTensor<T> xLocal = inputQueueX.AllocTensor<T>();
    DataCopyExtParams copyParams;
    copyParams.blockCount = 1;
    copyParams.blockLen = static_cast<uint32_t>(axis_ * static_cast<int64_t>(sizeof(T)));
    copyParams.srcStride = 0;
    copyParams.dstStride = 0;
    DataCopyPadExtParams<T> padParams;
    DataCopyPad(xLocal, inputGMX[sliceIdx * axis_], copyParams, padParams);
    inputQueueX.EnQue(xLocal);
}

template <typename T>
__aicore__ inline void Softmax<T>::CopyOut(int64_t sliceIdx)
{
    LocalTensor<T> yLocal = outputQueueY.DeQue<T>();
    DataCopyExtParams copyParams;
    copyParams.blockCount = 1;
    copyParams.blockLen = static_cast<uint32_t>(axis_ * static_cast<int64_t>(sizeof(T)));
    copyParams.srcStride = 0;
    copyParams.dstStride = 0;
    DataCopyPad(outputGMY[sliceIdx * axis_], yLocal, copyParams);
    outputQueueY.FreeTensor(yLocal);
}

template <typename T>
__aicore__ inline void Softmax<T>::SoftmaxVector(const LocalTensor<float>& f, const LocalTensor<float>& tmp,
                                                 const LocalTensor<float>& maxLocal,
                                                 const LocalTensor<float>& sumLocal)
{
    int32_t count = static_cast<int32_t>(axis_);
    ReduceMax(maxLocal, f, tmp, count, false);
    SyncEvent<HardEvent::V_S>();
    float maxVal = maxLocal.GetValue(0);

    Adds(f, f, -maxVal, count);
    PipeBarrier<PIPE_V>();
    Exp(f, f, count);
    PipeBarrier<PIPE_V>();

    ReduceSum(sumLocal, f, tmp, count);
    SyncEvent<HardEvent::V_S>();
    float sumVal = sumLocal.GetValue(0);
    Muls(f, f, 1.0f / sumVal, count);
    PipeBarrier<PIPE_V>();
}

template <typename T>
__aicore__ inline void Softmax<T>::Compute()
{
    LocalTensor<T> xLocal = inputQueueX.DeQue<T>();
    LocalTensor<T> yLocal = outputQueueY.AllocTensor<T>();

    if (axis_ == 1) {
        Duplicate(yLocal, static_cast<T>(1.0f), 1);
        inputQueueX.FreeTensor(xLocal);
        outputQueueY.EnQue(yLocal);
        return;
    }

    LocalTensor<float> f;
    LocalTensor<float> tmp = tmpBuf_.Get<float>();
    LocalTensor<float> maxLocal = maxBuf_.Get<float>();
    LocalTensor<float> sumLocal = sumBuf_.Get<float>();

    if constexpr (SoftmaxIsFloat<T>::value) {
        f = xLocal;
    } else {
        f = floatBuf_.Get<float>();
        Cast(f, xLocal, RoundMode::CAST_NONE, static_cast<uint32_t>(axis_));
        PipeBarrier<PIPE_V>();
        inputQueueX.FreeTensor(xLocal);
    }

    SoftmaxVector(f, tmp, maxLocal, sumLocal);

    if constexpr (SoftmaxIsFloat<T>::value) {
        Adds(yLocal, f, 0.0f, static_cast<int32_t>(axis_));
        PipeBarrier<PIPE_V>();
        inputQueueX.FreeTensor(xLocal);
    } else {
        Cast(yLocal, f, RoundMode::CAST_RINT, static_cast<uint32_t>(axis_));
        PipeBarrier<PIPE_V>();
    }
    outputQueueY.EnQue(yLocal);
}

template <typename T>
__aicore__ inline void Softmax<T>::ComputeStrided(int64_t sliceIdx)
{
    int64_t outerIdx = sliceIdx / inner_;
    int64_t innerIdx = sliceIdx % inner_;
    int64_t base = outerIdx * axis_ * inner_ + innerIdx;

    if (axis_ == 1) {
        outputGMY.SetValue(static_cast<uint64_t>(base), static_cast<T>(1.0f));
        return;
    }

    LocalTensor<T> mix = mixBuf_.Get<T>();
    for (int64_t j = 0; j < axis_; ++j) {
        mix.SetValue(static_cast<uint32_t>(j), inputGMX.GetValue(static_cast<uint64_t>(base + j * inner_)));
    }
    SyncEvent<HardEvent::S_V>();

    LocalTensor<float> f;
    LocalTensor<float> tmp = tmpBuf_.Get<float>();
    LocalTensor<float> maxLocal = maxBuf_.Get<float>();
    LocalTensor<float> sumLocal = sumBuf_.Get<float>();

    if constexpr (SoftmaxIsFloat<T>::value) {
        f = mix;
    } else {
        f = floatBuf_.Get<float>();
        Cast(f, mix, RoundMode::CAST_NONE, static_cast<uint32_t>(axis_));
        PipeBarrier<PIPE_V>();
    }

    SoftmaxVector(f, tmp, maxLocal, sumLocal);

    if constexpr (!SoftmaxIsFloat<T>::value) {
        Cast(mix, f, RoundMode::CAST_RINT, static_cast<uint32_t>(axis_));
    }
    SyncEvent<HardEvent::V_S>();

    for (int64_t j = 0; j < axis_; ++j) {
        outputGMY.SetValue(static_cast<uint64_t>(base + j * inner_), mix.GetValue(static_cast<uint32_t>(j)));
    }
}

template <typename T>
__aicore__ inline void Softmax<T>::Process()
{
    if (numSlices_ <= 0 || axis_ <= 0) {
        return;
    }
    int64_t start = static_cast<int64_t>(GetBlockIdx()) * blockLength_;
    int64_t end = start + blockLength_;
    if (end > numSlices_) {
        end = numSlices_;
    }
    for (int64_t s = start; s < end; ++s) {
        if (inner_ == 1) {
            CopyIn(s);
            Compute();
            CopyOut(s);
        } else {
            ComputeStrided(s);
        }
    }
    if (inner_ > 1) {
        // 非连续路径通过标量 SetValue 写 GM，数据先落在本核 DCache，需显式写回 GM。
        // 该路径由 host 固定为单核执行，不存在多核同 Cache Line 的覆盖问题。
        AscendC::DataCacheCleanAndInvalid<T, AscendC::CacheLine::ENTIRE_DATA_CACHE,
                                          AscendC::DcciDst::CACHELINE_OUT>(outputGMY);
        AscendC::PipeBarrier<PIPE_ALL>();
    }
}

} // namespace NsSoftmax
#endif // SOFTMAX_H