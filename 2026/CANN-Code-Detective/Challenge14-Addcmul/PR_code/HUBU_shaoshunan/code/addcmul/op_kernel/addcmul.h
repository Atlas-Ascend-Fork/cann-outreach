/*!
 * \file addcmul.h
 * \brief Addcmul 算子 kernel 类定义
 */

#ifndef ADDCMUL_H
#define ADDCMUL_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "addcmul_tiling_data.h"
#include "addcmul_tiling_key.h"

namespace NsAddcmul {

using namespace AscendC;

constexpr int32_t BUFFER_NUM = 2;
constexpr int64_t ALIGN_BYTES = 32;
constexpr int64_t MAX_UB_TILE_ELEMS = 4096;
constexpr int64_t INPUT_TENSORS = 3;

template <typename T>
class Addcmul {
public:
    __aicore__ inline Addcmul(){};

    __aicore__ inline void Init(GM_ADDR input, GM_ADDR x1, GM_ADDR x2, GM_ADDR y, const AddcmulTilingData* tilingData);
    __aicore__ inline void Process();

private:
    __aicore__ inline void CopyIn(int64_t progress, int64_t currentNum);
    __aicore__ inline void CopyOut(int64_t progress, int64_t currentNum);
    __aicore__ inline void Compute(int64_t currentNum);

private:
    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueue;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outputQueueY;
    TBuf<TPosition::VECCALC> calcBuf0;
    TBuf<TPosition::VECCALC> calcBuf1;
    TBuf<TPosition::VECCALC> calcBuf2;

    GlobalTensor<T> inputGMIn;
    GlobalTensor<T> inputGMX1;
    GlobalTensor<T> inputGMX2;
    GlobalTensor<T> outputGMY;

    int64_t blockLength_ = 0;
    int64_t ubLength_ = 0;
    float valueScalar_ = 1.0f;
};

template <typename T>
__aicore__ inline void Addcmul<T>::Init(GM_ADDR input, GM_ADDR x1, GM_ADDR x2, GM_ADDR y,
                                        const AddcmulTilingData* tilingData)
{
    int64_t blockIdx = static_cast<int64_t>(GetBlockIdx());
    int64_t startOffset = blockIdx * tilingData->blockFactor;
    int64_t remainNum = tilingData->totalNum - startOffset;
    if (remainNum < 0) {
        remainNum = 0;
    }
    blockLength_ = (remainNum < tilingData->blockFactor) ? remainNum : tilingData->blockFactor;

    constexpr int64_t alignElem = ALIGN_BYTES / static_cast<int64_t>(sizeof(T));
    int64_t ubFactor = tilingData->ubFactor;
    if (ubFactor <= 0 || ubFactor > MAX_UB_TILE_ELEMS) {
        ubFactor = MAX_UB_TILE_ELEMS;
    }
    ubFactor = ubFactor / alignElem * alignElem;
    if (ubFactor <= 0) {
        ubFactor = alignElem;
    }
    ubLength_ = ubFactor;
    valueScalar_ = tilingData->value;

    inputGMIn.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(input) + startOffset, blockLength_);
    inputGMX1.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x1) + startOffset, blockLength_);
    inputGMX2.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x2) + startOffset, blockLength_);
    outputGMY.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(y) + startOffset, blockLength_);

    pipe.InitBuffer(inputQueue, BUFFER_NUM,
                    static_cast<int32_t>(INPUT_TENSORS * ubLength_ * static_cast<int64_t>(sizeof(T))));
    pipe.InitBuffer(outputQueueY, BUFFER_NUM, static_cast<int32_t>(ubLength_ * static_cast<int64_t>(sizeof(T))));
    if constexpr (sizeof(T) == 2) {
        pipe.InitBuffer(calcBuf0, static_cast<int32_t>(ubLength_ * static_cast<int64_t>(sizeof(float))));
        pipe.InitBuffer(calcBuf1, static_cast<int32_t>(ubLength_ * static_cast<int64_t>(sizeof(float))));
        pipe.InitBuffer(calcBuf2, static_cast<int32_t>(ubLength_ * static_cast<int64_t>(sizeof(float))));
    }
}

template <typename T>
__aicore__ inline void Addcmul<T>::CopyIn(int64_t progress, int64_t currentNum)
{
    int64_t offset = progress * ubLength_;
    uint32_t byteLen = static_cast<uint32_t>(currentNum * static_cast<int64_t>(sizeof(T)));
    LocalTensor<T> inLocal = inputQueue.AllocTensor<T>();
    LocalTensor<T> x1Local = inLocal[ubLength_];
    LocalTensor<T> x2Local = inLocal[2 * ubLength_];
    if (byteLen % static_cast<uint32_t>(ALIGN_BYTES) == 0U) {
        DataCopy(inLocal, inputGMIn[offset], static_cast<int32_t>(currentNum));
        DataCopy(x1Local, inputGMX1[offset], static_cast<int32_t>(currentNum));
        DataCopy(x2Local, inputGMX2[offset], static_cast<int32_t>(currentNum));
    } else {
        DataCopyExtParams copyParams{1, byteLen, 0, 0, 0};
        DataCopyPadExtParams<T> padParams{false, 0, 0, 0};
        DataCopyPad(inLocal, inputGMIn[offset], copyParams, padParams);
        DataCopyPad(x1Local, inputGMX1[offset], copyParams, padParams);
        DataCopyPad(x2Local, inputGMX2[offset], copyParams, padParams);
    }
    inputQueue.EnQue(inLocal);
}

template <typename T>
__aicore__ inline void Addcmul<T>::Compute(int64_t currentNum)
{
    int32_t count = static_cast<int32_t>(currentNum);
    LocalTensor<T> inLocal = inputQueue.DeQue<T>();
    LocalTensor<T> x1Local = inLocal[ubLength_];
    LocalTensor<T> x2Local = inLocal[2 * ubLength_];
    LocalTensor<T> yLocal = outputQueueY.AllocTensor<T>();
    if constexpr (sizeof(T) == 4) {
        Mul(x1Local, x1Local, x2Local, count);
        Muls(x1Local, x1Local, valueScalar_, count);
        Add(yLocal, x1Local, inLocal, count);
    } else {
        LocalTensor<float> tmp0 = calcBuf0.Get<float>();
        LocalTensor<float> tmp1 = calcBuf1.Get<float>();
        LocalTensor<float> tmp2 = calcBuf2.Get<float>();
        Cast(tmp0, x1Local, RoundMode::CAST_NONE, count);
        Cast(tmp1, x2Local, RoundMode::CAST_NONE, count);
        Cast(tmp2, inLocal, RoundMode::CAST_NONE, count);
        Mul(tmp0, tmp0, tmp1, count);
        Muls(tmp0, tmp0, valueScalar_, count);
        Add(tmp0, tmp0, tmp2, count);
        Cast(yLocal, tmp0, RoundMode::CAST_RINT, count);
    }
    outputQueueY.EnQue(yLocal);
    inputQueue.FreeTensor(inLocal);
}

template <typename T>
__aicore__ inline void Addcmul<T>::CopyOut(int64_t progress, int64_t currentNum)
{
    int64_t offset = progress * ubLength_;
    uint32_t byteLen = static_cast<uint32_t>(currentNum * static_cast<int64_t>(sizeof(T)));
    LocalTensor<T> yLocal = outputQueueY.DeQue<T>();
    if (byteLen % static_cast<uint32_t>(ALIGN_BYTES) == 0U) {
        DataCopy(outputGMY[offset], yLocal, static_cast<int32_t>(currentNum));
    } else {
        DataCopyExtParams copyParams{1, byteLen, 0, 0, 0};
        DataCopyPad(outputGMY[offset], yLocal, copyParams);
    }
    outputQueueY.FreeTensor(yLocal);
}

template <typename T>
__aicore__ inline void Addcmul<T>::Process()
{
    int64_t tileNum = (blockLength_ + ubLength_ - 1) / ubLength_;
    for (int64_t i = 0; i < tileNum; ++i) {
        int64_t currentNum = blockLength_ - i * ubLength_;
        if (currentNum > ubLength_) {
            currentNum = ubLength_;
        }
        if (currentNum <= 0) {
            break;
        }
        CopyIn(i, currentNum);
        Compute(currentNum);
        CopyOut(i, currentNum);
    }
}

} // namespace NsAddcmul
#endif // ADDCMUL_H