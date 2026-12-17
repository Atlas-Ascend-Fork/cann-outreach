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
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueueX;
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueueX1;
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueueX2;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outputQueueY;
    TBuf<QuePosition::VECCALC> tmpBuf1;
    TBuf<QuePosition::VECCALC> tmpBuf2;

    GlobalTensor<T> inputGMX;
    GlobalTensor<T> inputGMX1;
    GlobalTensor<T> inputGMX2;
    GlobalTensor<T> outputGMY;

    float value_ = 1.0f;
    int64_t blockLength_ = 0;
    int64_t ubLength_ = 0;
};

// TODO: 实现具体的 kernel 逻辑
template <typename T>
__aicore__ inline void Addcmul<T>::Init(GM_ADDR input, GM_ADDR x1, GM_ADDR x2, GM_ADDR y, const AddcmulTilingData* tilingData)
{
    // TODO: 实现 Init 逻辑
    // 1. 属性 value 经 tilingData 下发
        value_ = tilingData->value;

        // 2. 本核的数据起点与长度（尾核可能不足 blockFactor）
        int64_t offset = static_cast<int64_t>(GetBlockIdx()) * tilingData->blockFactor;
        if (offset > tilingData->totalNum) {
            offset = tilingData->totalNum;
        }
        blockLength_ = tilingData->blockFactor;
        int64_t remain = tilingData->totalNum - offset;
        if (blockLength_ > remain) {
            blockLength_ = remain;
        }
        if (blockLength_ < 0) {
            blockLength_ = 0;
        }

        // 3. 三输入一输出的每核 GM 起始地址
        inputGMX.SetGlobalBuffer((__gm__ T*)input + offset, static_cast<uint32_t>(blockLength_));
        inputGMX1.SetGlobalBuffer((__gm__ T*)x1 + offset, static_cast<uint32_t>(blockLength_));
        inputGMX2.SetGlobalBuffer((__gm__ T*)x2 + offset, static_cast<uint32_t>(blockLength_));
        outputGMY.SetGlobalBuffer((__gm__ T*)y + offset, static_cast<uint32_t>(blockLength_));

        // 4. UB：三条输入队列 + 一条输出队列 + 两块临时 Tensor
        ubLength_ = tilingData->ubFactor;
        if (ubLength_ > blockLength_) {
            ubLength_ = blockLength_;
        }
        if (ubLength_ <= 0) {
            ubLength_ = 1;
        }
        uint32_t bufSize = static_cast<uint32_t>(ubLength_ * sizeof(T));
        pipe.InitBuffer(inputQueueX, BUFFER_NUM, bufSize);
        pipe.InitBuffer(inputQueueX1, BUFFER_NUM, bufSize);
        pipe.InitBuffer(inputQueueX2, BUFFER_NUM, bufSize);
        pipe.InitBuffer(outputQueueY, BUFFER_NUM, bufSize);
        pipe.InitBuffer(tmpBuf1, bufSize);
        pipe.InitBuffer(tmpBuf2, bufSize);
}

template <typename T>
__aicore__ inline void Addcmul<T>::CopyIn(int64_t progress, int64_t currentNum)
{
    // TODO: 实现 CopyIn 逻辑
     LocalTensor<T> inputLocal = inputQueueX.AllocTensor<T>();
        LocalTensor<T> x1Local = inputQueueX1.AllocTensor<T>();
        LocalTensor<T> x2Local = inputQueueX2.AllocTensor<T>();

        DataCopy(inputLocal, inputGMX[progress * ubLength_], static_cast<uint32_t>(currentNum));
        DataCopy(x1Local, inputGMX1[progress * ubLength_], static_cast<uint32_t>(currentNum));
        DataCopy(x2Local, inputGMX2[progress * ubLength_], static_cast<uint32_t>(currentNum));

        inputQueueX.EnQue(inputLocal);
        inputQueueX1.EnQue(x1Local);
        inputQueueX2.EnQue(x2Local);
}

template <typename T>
__aicore__ inline void Addcmul<T>::Compute(int64_t currentNum)
{
    // TODO: 实现 Compute 逻辑
    LocalTensor<T> inputLocal = inputQueueX.DeQue<T>();
        LocalTensor<T> x1Local = inputQueueX1.DeQue<T>();
        LocalTensor<T> x2Local = inputQueueX2.DeQue<T>();
        LocalTensor<T> yLocal = outputQueueY.AllocTensor<T>();
        LocalTensor<T> tmp1 = tmpBuf1.Get<T>();
        LocalTensor<T> tmp2 = tmpBuf2.Get<T>();

        uint32_t calCount = static_cast<uint32_t>(currentNum);
        // y = input + value * x1 * x2
        Mul(tmp1, x1Local, x2Local, calCount);           // tmp1 = x1 * x2
        Duplicate(tmp2, static_cast<T>(value_), calCount); // tmp2 = value
        Mul(tmp1, tmp1, tmp2, calCount);                 // tmp1 = value * x1 * x2
        Add(yLocal, tmp1, inputLocal, calCount);         // y = input + value * x1 * x2

        outputQueueY.EnQue(yLocal);
        inputQueueX.FreeTensor(inputLocal);
        inputQueueX1.FreeTensor(x1Local);
        inputQueueX2.FreeTensor(x2Local);
}

template <typename T>
__aicore__ inline void Addcmul<T>::CopyOut(int64_t progress, int64_t currentNum)
{
    // TODO: 实现 CopyOut 逻辑
     LocalTensor<T> yLocal = outputQueueY.DeQue<T>();
        DataCopy(outputGMY[progress * ubLength_], yLocal, static_cast<uint32_t>(currentNum));
        outputQueueY.FreeTensor(yLocal);
}

template <typename T>
__aicore__ inline void Addcmul<T>::Process()
{
    // TODO: 实现 Process 逻辑
     if (blockLength_ <= 0) {
            return;
        }
        int64_t loopCount = (blockLength_ + ubLength_ - 1) / ubLength_;
        for (int64_t i = 0; i < loopCount; i++) {
            int64_t currentNum = blockLength_ - i * ubLength_;
            if (currentNum > ubLength_) {
                currentNum = ubLength_;
            }
            CopyIn(i, currentNum);
            Compute(currentNum);
            CopyOut(i, currentNum);
        }
}

} // namespace NsAddcmul
#endif // ADDCMUL_H
