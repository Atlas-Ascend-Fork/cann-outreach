/*!
 * \file less_equal.h
 * \brief LessEqual 算子 kernel 类定义
 */

#ifndef LESSEQUAL_H
#define LESSEQUAL_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "less_equal_tiling_data.h"
#include "less_equal_tiling_key.h"

namespace NsLessEqual {

using namespace AscendC;

constexpr int32_t BUFFER_NUM = 2;
constexpr int64_t COPY_ALIGN_BYTES = 32;
constexpr int64_t CAST_CHUNK_ELEMS = 128;
constexpr int64_t SELECT_ALIGN_ELEMS = 256;
constexpr int64_t SELECT_REPEAT_ELEMS = 128;
constexpr int64_t SELECT_MAX_REPEAT = 252;
constexpr int64_t SELECT_MAX_ELEMS = SELECT_MAX_REPEAT * SELECT_REPEAT_ELEMS;
constexpr int64_t MAX_REPEAT_ELEMS = 64;
constexpr int64_t MAX_MAX_ELEMS = 252 * MAX_REPEAT_ELEMS;

template <typename T>
class LessEqual {
public:
    __aicore__ inline LessEqual(){};

    __aicore__ inline void Init(GM_ADDR x1, GM_ADDR x2, GM_ADDR y, const LessEqualTilingData* tilingData);
    __aicore__ inline void Process();

private:
    __aicore__ inline void CopyIn(int64_t progress, int64_t currentNum);
    __aicore__ inline void CopyOut(int64_t progress, int64_t currentNum);
    __aicore__ inline void Compute(int64_t currentNum);
    __aicore__ inline void InitSelectConst();

private:
    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueueX1;
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueueX2;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outputQueueY;
    TBuf<QuePosition::VECCALC> tempBuf1;
    TBuf<QuePosition::VECCALC> tempBuf2;
    TBuf<QuePosition::VECCALC> maskBuf;
    TBuf<QuePosition::VECCALC> trueBuf;
    TBuf<QuePosition::VECCALC> falseBuf;
    TBuf<QuePosition::VECCALC> selectBuf;

    GlobalTensor<T> inputGMX1;
    GlobalTensor<T> inputGMX2;
    GlobalTensor<uint8_t> outputGMY;

    int64_t blockLength_ = 0;
    int64_t ubLength_ = 0;
    int64_t alignedUbLength_ = 0;
};

template <typename T>
__aicore__ inline void LessEqual<T>::InitSelectConst()
{
    LocalTensor<half> trueLocal = trueBuf.Get<half>();
    LocalTensor<half> falseLocal = falseBuf.Get<half>();
    const half oneValue = 1;
    const half zeroValue = 0;
    for (int64_t i = 0; i < alignedUbLength_; i += CAST_CHUNK_ELEMS) {
        int64_t chunk = alignedUbLength_ - i;
        if (chunk > CAST_CHUNK_ELEMS) {
            chunk = CAST_CHUNK_ELEMS;
        }
        Duplicate(trueLocal[i], oneValue, static_cast<int32_t>(chunk));
        Duplicate(falseLocal[i], zeroValue, static_cast<int32_t>(chunk));
    }
}

template <typename T>
__aicore__ inline void LessEqual<T>::Init(GM_ADDR x1, GM_ADDR x2, GM_ADDR y, const LessEqualTilingData* tilingData)
{
    int64_t coreId = static_cast<int64_t>(GetBlockIdx());
    int64_t startOffset = coreId * tilingData->blockFactor;
    int64_t remain = tilingData->totalNum - startOffset;
    blockLength_ = tilingData->blockFactor;
    if (remain <= 0) {
        blockLength_ = 0;
        startOffset = tilingData->totalNum;
    } else if (blockLength_ > remain) {
        blockLength_ = remain;
    }
    ubLength_ = tilingData->ubFactor;
    alignedUbLength_ = (ubLength_ + SELECT_ALIGN_ELEMS - 1) / SELECT_ALIGN_ELEMS * SELECT_ALIGN_ELEMS;

    inputGMX1.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x1) + startOffset, static_cast<uint32_t>(blockLength_));
    inputGMX2.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x2) + startOffset, static_cast<uint32_t>(blockLength_));
    outputGMY.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(y) + startOffset, static_cast<uint32_t>(blockLength_));

    pipe.InitBuffer(inputQueueX1, BUFFER_NUM, alignedUbLength_ * static_cast<int64_t>(sizeof(T)));
    pipe.InitBuffer(inputQueueX2, BUFFER_NUM, alignedUbLength_ * static_cast<int64_t>(sizeof(T)));
    pipe.InitBuffer(outputQueueY, BUFFER_NUM, alignedUbLength_);
    pipe.InitBuffer(maskBuf, alignedUbLength_ / 8);
    pipe.InitBuffer(trueBuf, alignedUbLength_ * static_cast<int64_t>(sizeof(half)));
    pipe.InitBuffer(falseBuf, alignedUbLength_ * static_cast<int64_t>(sizeof(half)));
    pipe.InitBuffer(selectBuf, alignedUbLength_ * static_cast<int64_t>(sizeof(half)));
    if constexpr (IsSameType<T, int32_t>::value) {
        pipe.InitBuffer(tempBuf1, alignedUbLength_ * static_cast<int64_t>(sizeof(int32_t)));
    } else if constexpr (IsSameType<T, int8_t>::value) {
        pipe.InitBuffer(tempBuf1, alignedUbLength_ * static_cast<int64_t>(sizeof(half)));
        pipe.InitBuffer(tempBuf2, alignedUbLength_ * static_cast<int64_t>(sizeof(half)));
    }
    if (blockLength_ > 0 && ubLength_ > 0) {
        InitSelectConst();
    }
}

template <typename T>
__aicore__ inline void LessEqual<T>::CopyIn(int64_t progress, int64_t currentNum)
{
    LocalTensor<T> x1Local = inputQueueX1.AllocTensor<T>();
    LocalTensor<T> x2Local = inputQueueX2.AllocTensor<T>();
    int64_t offset = progress * ubLength_;
    if ((currentNum * static_cast<int64_t>(sizeof(T))) % COPY_ALIGN_BYTES == 0) {
        DataCopy(x1Local, inputGMX1[offset], static_cast<uint32_t>(currentNum));
        DataCopy(x2Local, inputGMX2[offset], static_cast<uint32_t>(currentNum));
    } else {
        DataCopyExtParams copyParams(1, static_cast<uint32_t>(currentNum * static_cast<int64_t>(sizeof(T))), 0, 0, 0);
        DataCopyPadExtParams<T> padParams;
        DataCopyPad(x1Local, inputGMX1[offset], copyParams, padParams);
        DataCopyPad(x2Local, inputGMX2[offset], copyParams, padParams);
    }
    inputQueueX1.EnQue(x1Local);
    inputQueueX2.EnQue(x2Local);
}

template <typename T>
__aicore__ inline void LessEqual<T>::Compute(int64_t currentNum)
{
    (void)currentNum;
    LocalTensor<T> x1Local = inputQueueX1.DeQue<T>();
    LocalTensor<T> x2Local = inputQueueX2.DeQue<T>();
    LocalTensor<uint8_t> yLocal = outputQueueY.AllocTensor<uint8_t>();
    LocalTensor<uint8_t> maskLocal = maskBuf.Get<uint8_t>();
    LocalTensor<half> trueLocal = trueBuf.Get<half>();
    LocalTensor<half> falseLocal = falseBuf.Get<half>();
    LocalTensor<half> selectLocal = selectBuf.Get<half>();

    if constexpr (IsSameType<T, int8_t>::value) {
        LocalTensor<half> halfX1 = tempBuf1.Get<half>();
        LocalTensor<half> halfX2 = tempBuf2.Get<half>();
        for (int64_t i = 0; i < alignedUbLength_; i += CAST_CHUNK_ELEMS) {
            int64_t chunk = alignedUbLength_ - i;
            if (chunk > CAST_CHUNK_ELEMS) {
                chunk = CAST_CHUNK_ELEMS;
            }
            Cast(halfX1[i], x1Local[i], RoundMode::CAST_NONE, static_cast<uint32_t>(chunk));
            Cast(halfX2[i], x2Local[i], RoundMode::CAST_NONE, static_cast<uint32_t>(chunk));
        }
        Compare(maskLocal, halfX1, halfX2, CMPMODE::LE, static_cast<uint32_t>(alignedUbLength_));
    } else if constexpr (IsSameType<T, int32_t>::value) {
        LocalTensor<int32_t> maxLocal = tempBuf1.Get<int32_t>();
        BinaryRepeatParams maxParams(1, 1, 1, DEFAULT_REPEAT_STRIDE, DEFAULT_REPEAT_STRIDE, DEFAULT_REPEAT_STRIDE);
        uint64_t maxMask[2] = {0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL};
        for (int64_t i = 0; i < alignedUbLength_; i += MAX_MAX_ELEMS) {
            int64_t chunk = alignedUbLength_ - i;
            if (chunk > MAX_MAX_ELEMS) {
                chunk = MAX_MAX_ELEMS;
            }
            Max(maxLocal[i], x1Local[i], x2Local[i], maxMask, static_cast<uint8_t>(chunk / MAX_REPEAT_ELEMS),
                maxParams);
        }
        Compare(maskLocal, maxLocal, x2Local, CMPMODE::EQ, static_cast<uint32_t>(alignedUbLength_));
    } else {
        Compare(maskLocal, x1Local, x2Local, CMPMODE::LE, static_cast<uint32_t>(alignedUbLength_));
    }

    BinaryRepeatParams selectParams(1, 1, 1, DEFAULT_REPEAT_STRIDE, DEFAULT_REPEAT_STRIDE, DEFAULT_REPEAT_STRIDE);
    uint64_t selectMask[2] = {0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL};
    for (int64_t i = 0; i < alignedUbLength_; i += SELECT_MAX_ELEMS) {
        int64_t chunk = alignedUbLength_ - i;
        if (chunk > SELECT_MAX_ELEMS) {
            chunk = SELECT_MAX_ELEMS;
        }
        Select(selectLocal[i], maskLocal[i / 8], trueLocal[i], falseLocal[i],
            SELMODE::VSEL_TENSOR_TENSOR_MODE, selectMask, static_cast<uint8_t>(chunk / SELECT_REPEAT_ELEMS),
            selectParams);
    }

    LocalTensor<int8_t> yInt8 = yLocal.ReinterpretCast<int8_t>();
    for (int64_t i = 0; i < alignedUbLength_; i += CAST_CHUNK_ELEMS) {
        int64_t chunk = alignedUbLength_ - i;
        if (chunk > CAST_CHUNK_ELEMS) {
            chunk = CAST_CHUNK_ELEMS;
        }
        Cast(yInt8[i], selectLocal[i], RoundMode::CAST_NONE, static_cast<uint32_t>(chunk));
    }

    outputQueueY.EnQue(yLocal);
    inputQueueX1.FreeTensor(x1Local);
    inputQueueX2.FreeTensor(x2Local);
}

template <typename T>
__aicore__ inline void LessEqual<T>::CopyOut(int64_t progress, int64_t currentNum)
{
    LocalTensor<uint8_t> yLocal = outputQueueY.DeQue<uint8_t>();
    int64_t offset = progress * ubLength_;
    if (currentNum % COPY_ALIGN_BYTES == 0) {
        DataCopy(outputGMY[offset], yLocal, static_cast<uint32_t>(currentNum));
    } else {
        DataCopyExtParams copyParams(1, static_cast<uint32_t>(currentNum), 0, 0, 0);
        DataCopyPad(outputGMY[offset], yLocal, copyParams);
    }
    outputQueueY.FreeTensor(yLocal);
}

template <typename T>
__aicore__ inline void LessEqual<T>::Process()
{
    if (blockLength_ <= 0 || ubLength_ <= 0) {
        return;
    }
    int64_t loopCount = (blockLength_ + ubLength_ - 1) / ubLength_;
    for (int64_t i = 0; i < loopCount; ++i) {
        int64_t currentNum = ubLength_;
        if (i == loopCount - 1) {
            currentNum = blockLength_ - i * ubLength_;
        }
        CopyIn(i, currentNum);
        Compute(currentNum);
        CopyOut(i, currentNum);
    }
}

} // namespace NsLessEqual
#endif // LESSEQUAL_H
