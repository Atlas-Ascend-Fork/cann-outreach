/*!
- \file less_equal.h
- \brief LessEqual 算子 kernel 类定义
 */

#ifndef LESSEQUAL_H
#define LESSEQUAL_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "less_equal_tiling_data.h"
#include "less_equal_tiling_key.h"

namespace NsLessEqual {

using namespace AscendC;

constexpr int32_t BUFFER_NUM = 1;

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
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueueX;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outputQueueY;

    TBuf<QuePosition::VECCALC> maskBuf;
    TBuf<QuePosition::VECCALC> trueBuf;
    TBuf<QuePosition::VECCALC> falseBuf;
    TBuf<QuePosition::VECCALC> selBuf;

    GlobalTensor<T> inputGMX1;
    GlobalTensor<T> inputGMX2;
    GlobalTensor<uint8_t> outputGMY;

    int64_t blockLength_ = 0;
    int64_t ubLength_ = 0;
};

template <typename T>
__aicore__ inline void LessEqual<T>::Init(GM_ADDR x1, GM_ADDR x2, GM_ADDR y, const LessEqualTilingData* tilingData)
{
    int64_t coreIdx = GetBlockIdx();
    int64_t offset = coreIdx * tilingData->blockFactor;
    if (offset >= tilingData->totalNum) {
        blockLength_ = 0;
        return;
    }

    int64_t remain = tilingData->totalNum - offset;
    blockLength_ = (remain < tilingData->blockFactor) ? remain : tilingData->blockFactor;
    ubLength_ = tilingData->ubFactor;

    inputGMX1.SetGlobalBuffer((__gm__ T*)x1 + offset, blockLength_);
    inputGMX2.SetGlobalBuffer((__gm__ T*)x2 + offset, blockLength_);
    outputGMY.SetGlobalBuffer((__gm__ uint8_t*)y + offset, blockLength_);

    // 合并 X1 和 X2 到同一个输入队列，减少一半硬件同步开销
    pipe.InitBuffer(inputQueueX, BUFFER_NUM, 2 * ubLength_ * sizeof(T));
    pipe.InitBuffer(outputQueueY, BUFFER_NUM, ubLength_ * sizeof(uint8_t));

    pipe.InitBuffer(maskBuf, ubLength_ * sizeof(uint8_t));
    pipe.InitBuffer(trueBuf, ubLength_ * sizeof(half));
    pipe.InitBuffer(falseBuf, ubLength_ * sizeof(half));
    pipe.InitBuffer(selBuf, ubLength_ * sizeof(half));
}

template <typename T>
__aicore__ inline void LessEqual<T>::CopyIn(int64_t progress, int64_t currentNum)
{
    LocalTensor<T> xLocal = inputQueueX.AllocTensor<T>();

    int64_t offset = progress * ubLength_;
    DataCopy(xLocal, inputGMX1[offset], currentNum);
    DataCopy(xLocal[ubLength_], inputGMX2[offset], currentNum);

    inputQueueX.EnQue<T>(xLocal);
}

template <typename T>
__aicore__ inline void LessEqual<T>::Compute(int64_t currentNum)
{
    LocalTensor<T> xLocal = inputQueueX.DeQue<T>();
    LocalTensor<uint8_t> yLocal = outputQueueY.AllocTensor<uint8_t>();

    LocalTensor<uint8_t> maskLocal = maskBuf.Get<uint8_t>();
    LocalTensor<half> trueLocal = trueBuf.Get<half>();
    LocalTensor<half> falseLocal = falseBuf.Get<half>();
    LocalTensor<half> selLocal = selBuf.Get<half>();

    int64_t calCount = ((currentNum + 127) / 128) * 128;

    Compare(maskLocal, xLocal, xLocal[ubLength_], CMPMODE::LE, calCount);
    Select(selLocal, maskLocal, trueLocal, falseLocal, SELMODE::VSEL_TENSOR_TENSOR_MODE, calCount);
    Cast(yLocal, selLocal, RoundMode::CAST_NONE, calCount);

    outputQueueY.EnQue<uint8_t>(yLocal);
    inputQueueX.FreeTensor(xLocal);
}

template <typename T>
__aicore__ inline void LessEqual<T>::CopyOut(int64_t progress, int64_t currentNum)
{
    LocalTensor<uint8_t> yLocal = outputQueueY.DeQue<uint8_t>();
    int64_t offset = progress * ubLength_;
    DataCopy(outputGMY[offset], yLocal, currentNum);
    outputQueueY.FreeTensor(yLocal);
}

template <typename T>
__aicore__ inline void LessEqual<T>::Process()
{
    if (blockLength_ <= 0) {
        return;
    }

    int64_t loopCount = (blockLength_ + ubLength_ - 1) / ubLength_;
    for (int64_t i = 0; i < loopCount; i++) {
        int64_t remain = blockLength_ - i * ubLength_;
        int64_t currentNum = (remain < ubLength_) ? remain : ubLength_;

        // 先发射 MTE2 搬运
        CopyIn(i, currentNum);

        // 趁着 MTE2 在搬运数据，并行用 Vector 单元填充 1.0 和 0.0
        if (i == 0) {
            int64_t calCount = ((currentNum + 127) / 128) * 128;
            LocalTensor<half> trueLocal = trueBuf.Get<half>();
            LocalTensor<half> falseLocal = falseBuf.Get<half>();
            Duplicate<half>(trueLocal, static_cast<half>(1.0), calCount);
            Duplicate<half>(falseLocal, static_cast<half>(0.0), calCount);
        }

        Compute(currentNum);
        CopyOut(i, currentNum);
    }
}

} // namespace NsLessEqual
#endif // LESSEQUAL_H