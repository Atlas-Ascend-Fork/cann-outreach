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

private:
    TPipe pipe;
    TQue<QuePosition::VECIN,  BUFFER_NUM> inputQueueX1;
    TQue<QuePosition::VECIN,  BUFFER_NUM> inputQueueX2;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outputQueueY;     // uint8_t 输出
    TBuf<TPosition::VECCALC> maskBuf;                       // uint8_t 掩码
    TBuf<TPosition::VECCALC> tmpBuf;                        // T 类型 0/1 中间值

    GlobalTensor<T>       inputGMX1;
    GlobalTensor<T>       inputGMX2;
    GlobalTensor<uint8_t> outputGMY;

    int64_t blockLength_ = 0;
    int64_t ubLength_    = 0;
};

// TODO: 实现具体的 kernel 逻辑
template <typename T>
__aicore__ inline void LessEqual<T>::Init(GM_ADDR x1, GM_ADDR x2, GM_ADDR y,
                                          const LessEqualTilingData* tilingData)
{
    int64_t totalNum    = tilingData->totalNum;
    int64_t blockFactor = tilingData->blockFactor;
    ubLength_           = tilingData->ubFactor;
    if (ubLength_ < 1) ubLength_ = 1;   // 防止后面除 0

    int64_t coreIdx     = static_cast<int64_t>(GetBlockIdx());
    int64_t startOffset = coreIdx * blockFactor;
    if (startOffset >= totalNum) {      // 该核没有元素
        blockLength_ = 0;
        return;
    }
    int64_t endOffset = startOffset + blockFactor;
    if (endOffset > totalNum) endOffset = totalNum;
    blockLength_ = endOffset - startOffset;

    inputGMX1.SetGlobalBuffer((__gm__ T*)x1 + startOffset, blockLength_);
    inputGMX2.SetGlobalBuffer((__gm__ T*)x2 + startOffset, blockLength_);
    outputGMY.SetGlobalBuffer((__gm__ uint8_t*)y + startOffset, blockLength_);

    pipe.InitBuffer(inputQueueX1, BUFFER_NUM, ubLength_ * sizeof(T));
    pipe.InitBuffer(inputQueueX2, BUFFER_NUM, ubLength_ * sizeof(T));
    pipe.InitBuffer(outputQueueY, BUFFER_NUM, ubLength_ * sizeof(uint8_t));
    pipe.InitBuffer(maskBuf, ubLength_ * sizeof(uint8_t));
    pipe.InitBuffer(tmpBuf,  ubLength_ * sizeof(half));
}
template <typename T>
__aicore__ inline void LessEqual<T>::CopyIn(int64_t progress, int64_t currentNum)
{
    LocalTensor<T> x1Local = inputQueueX1.AllocTensor<T>();
    LocalTensor<T> x2Local = inputQueueX2.AllocTensor<T>();

    DataCopyExtParams copyParams;
    copyParams.blockCount = 1;
    copyParams.blockLen   = static_cast<uint32_t>(currentNum * sizeof(T));
    copyParams.srcStride  = 0;
    copyParams.dstStride  = 0;

    DataCopyPadExtParams<T> padParams;
    padParams.isPad = false;

    DataCopyPad(x1Local, inputGMX1[progress * ubLength_], copyParams, padParams);
    DataCopyPad(x2Local, inputGMX2[progress * ubLength_], copyParams, padParams);

    inputQueueX1.EnQue(x1Local);
    inputQueueX2.EnQue(x2Local);
}

template <typename T>
__aicore__ inline void LessEqual<T>::Compute(int64_t currentNum)
{
    uint32_t n = static_cast<uint32_t>(currentNum);

    LocalTensor<T>       x1Local   = inputQueueX1.DeQue<T>();
    LocalTensor<T>       x2Local   = inputQueueX2.DeQue<T>();
    LocalTensor<uint8_t> yLocal    = outputQueueY.AllocTensor<uint8_t>();
    LocalTensor<uint8_t> maskLocal = maskBuf.Get<uint8_t>();
    LocalTensor<half>    tmpLocal  = tmpBuf.Get<half>();       // half 域

    // (1) Compare：mask[i] = (x1 <= x2)，uint8 0/1
    Compare(maskLocal, x1Local, x2Local, CMPMODE::LE, n);

    // (2) half 域构造全 1.0h
    Duplicate<half>(tmpLocal, static_cast<half>(1), n);

    // (3) Select：tmp[i] = mask[i] ? 1.0h : 0.0h
    //     dst/src0 均为 half，src 标量为 half，全部落在 vsel 白名单
    Select(tmpLocal, maskLocal, tmpLocal, static_cast<half>(0),
           SELMODE::VSEL_TENSOR_SCALAR_MODE, n);

    // (4) Cast：half -> uint8_t（V220 直接支持该重载）
    Cast(yLocal, tmpLocal, RoundMode::CAST_NONE, n);

    outputQueueY.EnQue(yLocal);
    inputQueueX1.FreeTensor(x1Local);
    inputQueueX2.FreeTensor(x2Local);
}


template <typename T>
__aicore__ inline void LessEqual<T>::CopyOut(int64_t progress, int64_t currentNum)
{
    LocalTensor<uint8_t> yLocal = outputQueueY.DeQue<uint8_t>();

    DataCopyExtParams outParams;
    outParams.blockCount = 1;
    outParams.blockLen   = static_cast<uint32_t>(currentNum * sizeof(uint8_t));
    outParams.srcStride  = 0;
    outParams.dstStride  = 0;

    DataCopyPad(outputGMY[progress * ubLength_], yLocal, outParams);
    outputQueueY.FreeTensor(yLocal);
}

template <typename T>
__aicore__ inline void LessEqual<T>::Process()
{
    if (blockLength_ == 0) return;   // 该核无数据，直接退出

    int64_t loopCount = (blockLength_ + ubLength_ - 1) / ubLength_;
    for (int64_t i = 0; i < loopCount; ++i) {
        int64_t currentNum = (i == loopCount - 1)
                             ? (blockLength_ - i * ubLength_)
                             : ubLength_;
        CopyIn(i, currentNum);
        Compute(currentNum);
        CopyOut(i, currentNum);
    }
}

} // namespace NsLessEqual
#endif // LESSEQUAL_H
