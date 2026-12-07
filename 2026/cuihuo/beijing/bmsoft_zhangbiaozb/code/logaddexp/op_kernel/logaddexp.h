/*!
 * \file logaddexp.h
 * \brief Logaddexp 算子 kernel 类定义
 */

#ifndef LOGADDEXP_H
#define LOGADDEXP_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "logaddexp_tiling_data.h"
#include "logaddexp_tiling_key.h"

namespace NsLogaddexp {

using namespace AscendC;

constexpr int32_t BUFFER_NUM = 2;

template <typename T>
struct IsFloat {
    static constexpr bool value = false;
};

template <>
struct IsFloat<float> {
    static constexpr bool value = true;
};

template <typename T>
class Logaddexp {
public:
    __aicore__ inline Logaddexp(){};

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, GM_ADDR z, const LogaddexpTilingData* tilingData);
    __aicore__ inline void Process();

private:
    __aicore__ inline void CopyIn(int64_t gmOffset, int64_t num, int64_t alignedNum);
    __aicore__ inline void CopyOut(int64_t gmOffset, int64_t num, int64_t alignedNum);
    __aicore__ inline void Compute(int64_t num, int64_t alignedNum);

private:
    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> inQueueX;
    TQue<QuePosition::VECIN, BUFFER_NUM> inQueueY;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outQueueZ;
    TBuf<TPosition::VECCALC> tmpBuf;
    // 仅在 half/bfloat16 分支使用：Cast 到 float 的中间 buffer
    TBuf<TPosition::VECCALC> xFloatBuf;
    TBuf<TPosition::VECCALC> yFloatBuf;
    TBuf<TPosition::VECCALC> zFloatBuf;

    GlobalTensor<T> inputGMX;
    GlobalTensor<T> inputGMY;
    GlobalTensor<T> outputGMZ;

    int64_t blockOffset_ = 0;
    int64_t blockLength_ = 0;
    int64_t ubFactor_ = 1;
    int64_t totalNum_ = 0;
};

__aicore__ inline int64_t AlignUp(int64_t value, int64_t align)
{
    return (value + align - 1) / align * align;
}

template <typename T>
__aicore__ inline void Logaddexp<T>::Init(GM_ADDR x, GM_ADDR y, GM_ADDR z, const LogaddexpTilingData* tilingData)
{
    constexpr int64_t alignElem = 32 / static_cast<int64_t>(sizeof(T));

    const int64_t blockIdx = static_cast<int64_t>(AscendC::GetBlockIdx());
    totalNum_ = tilingData->totalNum;
    ubFactor_ = tilingData->ubFactor;
    if (ubFactor_ < 1) {
        ubFactor_ = 1;
    }
    ubFactor_ = AlignUp(ubFactor_, alignElem);

    blockOffset_ = blockIdx * tilingData->blockFactor;
    int64_t remain = totalNum_ - blockOffset_;
    blockLength_ = remain < tilingData->blockFactor ? remain : tilingData->blockFactor;
    if (blockLength_ <= 0) {
        // 空核直接跳过，不初始化 buffer
        blockLength_ = 0;
        return;
    }

    inputGMX.SetGlobalBuffer((__gm__ T*)x, totalNum_);
    inputGMY.SetGlobalBuffer((__gm__ T*)y, totalNum_);
    outputGMZ.SetGlobalBuffer((__gm__ T*)z, totalNum_);

    pipe.InitBuffer(inQueueX, BUFFER_NUM, AlignUp(ubFactor_ * static_cast<int64_t>(sizeof(T)), 32));
    pipe.InitBuffer(inQueueY, BUFFER_NUM, AlignUp(ubFactor_ * static_cast<int64_t>(sizeof(T)), 32));
    pipe.InitBuffer(outQueueZ, BUFFER_NUM, AlignUp(ubFactor_ * static_cast<int64_t>(sizeof(T)), 32));
    pipe.InitBuffer(tmpBuf, AlignUp(ubFactor_ * static_cast<int64_t>(sizeof(float)), 32));
    if constexpr (!IsFloat<T>::value) {
        pipe.InitBuffer(xFloatBuf, AlignUp(ubFactor_ * static_cast<int64_t>(sizeof(float)), 32));
        pipe.InitBuffer(yFloatBuf, AlignUp(ubFactor_ * static_cast<int64_t>(sizeof(float)), 32));
        pipe.InitBuffer(zFloatBuf, AlignUp(ubFactor_ * static_cast<int64_t>(sizeof(float)), 32));
    }
}

template <typename T>
__aicore__ inline void Logaddexp<T>::CopyIn(int64_t gmOffset, int64_t num, int64_t alignedNum)
{
    LocalTensor<T> xLocal = inQueueX.AllocTensor<T>();
    LocalTensor<T> yLocal = inQueueY.AllocTensor<T>();

    if (num == alignedNum) {
        // 完整 32B 对齐块：DataCopy，blockLen 以 32B 为单位
        DataCopyParams copyParams(1, static_cast<uint16_t>(alignedNum * static_cast<int64_t>(sizeof(T)) / 32), 0, 0);
        DataCopy(xLocal, inputGMX[gmOffset], copyParams);
        DataCopy(yLocal, inputGMY[gmOffset], copyParams);
    } else {
        DataCopyExtParams copyParams{1, static_cast<uint32_t>(num * static_cast<int64_t>(sizeof(T))), 0, 0, 0};
        DataCopyPadExtParams<T> padParams{false, 0, 0, 0};
        DataCopyPad(xLocal, inputGMX[gmOffset], copyParams, padParams);
        DataCopyPad(yLocal, inputGMY[gmOffset], copyParams, padParams);
    }

    inQueueX.EnQue(xLocal);
    inQueueY.EnQue(yLocal);
}

template <typename T>
__aicore__ inline void Logaddexp<T>::Compute(int64_t num, int64_t alignedNum)
{
    LocalTensor<T> z = outQueueZ.AllocTensor<T>();
    LocalTensor<T> x = inQueueX.DeQue<T>();
    LocalTensor<T> y = inQueueY.DeQue<T>();
    LocalTensor<float> t = tmpBuf.Get<float>();
    const int32_t count = static_cast<int32_t>(alignedNum > num ? alignedNum : num);

    // 稳定形式：z = max(x,y) + ln(1 + exp(-|x-y|))
    if constexpr (IsFloat<T>::value) {
        Max(z, x, y, count);
        Sub(t, x, y, count);
        Abs(t, t, count);
        Muls(t, t, static_cast<float>(-1.0f), count);
        Exp(t, t, count);
        Adds(t, t, static_cast<float>(1.0f), count);
        Ln(t, t, count);
        Add(z, z, t, count);
    } else {
        LocalTensor<float> xf = xFloatBuf.Get<float>();
        LocalTensor<float> yf = yFloatBuf.Get<float>();
        LocalTensor<float> zf = zFloatBuf.Get<float>();
        Cast(xf, x, RoundMode::CAST_NONE, count);
        Cast(yf, y, RoundMode::CAST_NONE, count);
        Max(zf, xf, yf, count);
        Sub(t, xf, yf, count);
        Abs(t, t, count);
        Muls(t, t, static_cast<float>(-1.0f), count);
        Exp(t, t, count);
        Adds(t, t, static_cast<float>(1.0f), count);
        Ln(t, t, count);
        Add(zf, zf, t, count);
        Cast(z, zf, RoundMode::CAST_RINT, count);
    }

    outQueueZ.EnQue(z);
    inQueueX.FreeTensor(x);
    inQueueY.FreeTensor(y);
}

template <typename T>
__aicore__ inline void Logaddexp<T>::CopyOut(int64_t gmOffset, int64_t num, int64_t alignedNum)
{
    LocalTensor<T> z = outQueueZ.DeQue<T>();

    if (num == alignedNum) {
        DataCopyParams copyParams(1, static_cast<uint16_t>(alignedNum * static_cast<int64_t>(sizeof(T)) / 32), 0, 0);
        DataCopy(outputGMZ[gmOffset], z, copyParams);
    } else {
        // 尾块只写回 num 个有效元素
        DataCopyExtParams copyParams{1, static_cast<uint32_t>(num * static_cast<int64_t>(sizeof(T))), 0, 0, 0};
        DataCopyPad(outputGMZ[gmOffset], z, copyParams);
    }

    outQueueZ.FreeTensor(z);
}

template <typename T>
__aicore__ inline void Logaddexp<T>::Process()
{
    constexpr int64_t alignElem = 32 / static_cast<int64_t>(sizeof(T));
    if (blockLength_ <= 0) {
        return;
    }

    for (int64_t off = 0; off < blockLength_; off += ubFactor_) {
        int64_t n = blockLength_ - off;
        if (n > ubFactor_) {
            n = ubFactor_;
        }
        const int64_t alignedNum = AlignUp(n, alignElem);
        CopyIn(blockOffset_ + off, n, alignedNum);
        Compute(n, alignedNum);
        CopyOut(blockOffset_ + off, n, alignedNum);
    }
}

} // namespace NsLogaddexp
#endif // LOGADDEXP_H

