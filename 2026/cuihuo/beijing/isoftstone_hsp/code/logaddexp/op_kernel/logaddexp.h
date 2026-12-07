/*!
 * \file logaddexp.h
 * \brief Logaddexp 算子 kernel 类定义
 */

#ifndef LOGADDEXP_H
#define LOGADDEXP_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "logaddexp_tiling_data.h"

namespace NsLogaddexp {

using namespace AscendC;

constexpr int32_t BUFFER_NUM = 2;

template <typename T>
class Logaddexp {
public:
    __aicore__ inline Logaddexp(){};

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, GM_ADDR z, const LogaddexpTilingData* tilingData);
    __aicore__ inline void Process();

private:
    __aicore__ inline void CopyIn(int64_t progress, int64_t currentNum);
    __aicore__ inline void CopyOut(int64_t progress, int64_t currentNum);
    __aicore__ inline void Compute(int64_t currentNum);

private:
    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueueX;
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueueY;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outputQueueZ;
    TBuf<TPosition::VECCALC> calcBuf;

    GlobalTensor<T> inputGMX;
    GlobalTensor<T> inputGMY;
    GlobalTensor<T> outputGMZ;

    int64_t blockLength_ = 0;
    int64_t ubLength_ = 0;
};

template <typename T>
__aicore__ inline void Logaddexp<T>::Init(GM_ADDR x, GM_ADDR y, GM_ADDR z, const LogaddexpTilingData* tilingData)
{
    int64_t start = static_cast<int64_t>(GetBlockIdx()) * tilingData->blockFactor;
    int64_t totalNum = tilingData->totalNum;
    blockLength_ = (start < totalNum) ? (totalNum - start) : 0;
    if (blockLength_ > tilingData->blockFactor) {
        blockLength_ = tilingData->blockFactor;
    }
    ubLength_ = tilingData->ubFactor;

    inputGMX.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x) + start, totalNum - start);
    inputGMY.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(y) + start, totalNum - start);
    outputGMZ.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(z) + start, totalNum - start);

    pipe.InitBuffer(inputQueueX, BUFFER_NUM, ubLength_ * sizeof(T));
    pipe.InitBuffer(inputQueueY, BUFFER_NUM, ubLength_ * sizeof(T));
    pipe.InitBuffer(outputQueueZ, BUFFER_NUM, ubLength_ * sizeof(T));
    // fp32 中间量: t 缓冲 + (half 路径) 的 fx/fy 转换缓冲
    pipe.InitBuffer(calcBuf, static_cast<uint32_t>(ubLength_ * sizeof(float) * 3));
}

template <typename T>
__aicore__ inline void Logaddexp<T>::CopyIn(int64_t progress, int64_t currentNum)
{
    LocalTensor<T> xLocal = inputQueueX.AllocTensor<T>();
    LocalTensor<T> yLocal = inputQueueY.AllocTensor<T>();

    DataCopyExtParams copyParams(1, static_cast<uint32_t>(currentNum * sizeof(T)), 0, 0, 0);
    DataCopyPadExtParams<T> padParams;
    DataCopyPad(xLocal, inputGMX[progress], copyParams, padParams);
    DataCopyPad(yLocal, inputGMY[progress], copyParams, padParams);

    inputQueueX.EnQue(xLocal);
    inputQueueY.EnQue(yLocal);
}

template <typename T>
__aicore__ inline void Logaddexp<T>::Compute(int64_t currentNum)
{
    LocalTensor<T> xLocal = inputQueueX.DeQue<T>();
    LocalTensor<T> yLocal = inputQueueY.DeQue<T>();
    LocalTensor<T> zLocal = outputQueueZ.AllocTensor<T>();

    LocalTensor<float> calc = calcBuf.Get<float>();
    LocalTensor<float> bufT = calc;
    int32_t count = static_cast<int32_t>(currentNum);

    if constexpr (sizeof(T) == sizeof(float)) {
        // t = log1p(exp(-|x - y|))
        Sub(bufT, xLocal, yLocal, count);
        Abs(bufT, bufT, count);
        Muls(bufT, bufT, static_cast<float>(-1.0), count);
        Exp(bufT, bufT, static_cast<uint32_t>(currentNum));
        Adds(bufT, bufT, static_cast<float>(1.0), count);
        Log(bufT, bufT, static_cast<uint32_t>(currentNum));
        // z = max(x, y) + t
        Max(zLocal, xLocal, yLocal, count);
        Add(zLocal, zLocal, bufT, count);
    } else {
        LocalTensor<float> bufX = calc[ubLength_];
        LocalTensor<float> bufY = calc[ubLength_ * 2];
        Cast(bufX, xLocal, RoundMode::CAST_NONE, count);
        Cast(bufY, yLocal, RoundMode::CAST_NONE, count);

        Sub(bufT, bufX, bufY, count);
        Abs(bufT, bufT, count);
        Muls(bufT, bufT, static_cast<float>(-1.0), count);
        Exp(bufT, bufT, static_cast<uint32_t>(currentNum));
        Adds(bufT, bufT, static_cast<float>(1.0), count);
        Log(bufT, bufT, static_cast<uint32_t>(currentNum));
        Max(bufX, bufX, bufY, count);
        Add(bufX, bufX, bufT, count);
        Cast(zLocal, bufX, RoundMode::CAST_RINT, count);
    }

    outputQueueZ.EnQue(zLocal);
    inputQueueX.FreeTensor(xLocal);
    inputQueueY.FreeTensor(yLocal);
}

template <typename T>
__aicore__ inline void Logaddexp<T>::CopyOut(int64_t progress, int64_t currentNum)
{
    LocalTensor<T> zLocal = outputQueueZ.DeQue<T>();
    DataCopyExtParams copyParams(1, static_cast<uint32_t>(currentNum * sizeof(T)), 0, 0, 0);
    DataCopyPad(outputGMZ[progress], zLocal, copyParams);
    outputQueueZ.FreeTensor(zLocal);
}

template <typename T>
__aicore__ inline void Logaddexp<T>::Process()
{
    if (blockLength_ <= 0 || ubLength_ <= 0) {
        return;
    }
    for (int64_t offset = 0; offset < blockLength_; offset += ubLength_) {
        int64_t currentNum = blockLength_ - offset;
        if (currentNum > ubLength_) {
            currentNum = ubLength_;
        }
        CopyIn(offset, currentNum);
        Compute(currentNum);
        CopyOut(offset, currentNum);
    }
}

} // namespace NsLogaddexp
#endif // LOGADDEXP_H
