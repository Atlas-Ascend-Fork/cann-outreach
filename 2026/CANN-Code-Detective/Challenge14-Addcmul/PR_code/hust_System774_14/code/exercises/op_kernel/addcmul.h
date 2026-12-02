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
    TBuf<QuePosition::VECCALC> floatInputBuffer;
    TBuf<QuePosition::VECCALC> floatX1Buffer;
    TBuf<QuePosition::VECCALC> floatX2Buffer;

    GlobalTensor<T> inputGMX;
    GlobalTensor<T> inputGMX1;
    GlobalTensor<T> inputGMX2;
    GlobalTensor<T> outputGMY;

    int64_t blockLength_ = 0;
    int64_t ubLength_ = 0;
    float value_ = 1.0f;
};
template <typename T>
__aicore__ inline void Addcmul<T>::Init(GM_ADDR input, GM_ADDR x1, GM_ADDR x2, GM_ADDR y, const AddcmulTilingData* tilingData)
{
    // 四路 GM 使用相同偏移；最后一核只处理剩余的有效元素。
    const int64_t offset = static_cast<int64_t>(GetBlockIdx()) * tilingData->blockFactor;
    if (offset >= tilingData->totalNum) {
        return;
    }
    const int64_t remaining = tilingData->totalNum - offset;
    blockLength_ = remaining < tilingData->blockFactor ? remaining : tilingData->blockFactor;
    ubLength_ = tilingData->ubFactor;
    value_ = tilingData->value;
    inputGMX.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(input) + offset, blockLength_);
    inputGMX1.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x1) + offset, blockLength_);
    inputGMX2.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x2) + offset, blockLength_);
    outputGMY.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(y) + offset, blockLength_);
    pipe.InitBuffer(inputQueueX, BUFFER_NUM, ubLength_ * sizeof(T));
    pipe.InitBuffer(inputQueueX1, BUFFER_NUM, ubLength_ * sizeof(T));
    pipe.InitBuffer(inputQueueX2, BUFFER_NUM, ubLength_ * sizeof(T));
    pipe.InitBuffer(outputQueueY, BUFFER_NUM, ubLength_ * sizeof(T));
    pipe.InitBuffer(floatInputBuffer, ubLength_ * sizeof(float));
    pipe.InitBuffer(floatX1Buffer, ubLength_ * sizeof(float));
    pipe.InitBuffer(floatX2Buffer, ubLength_ * sizeof(float));
}

template <typename T>
__aicore__ inline void Addcmul<T>::CopyIn(int64_t progress, int64_t currentNum)
{
    LocalTensor<T> inputLocal = inputQueueX.AllocTensor<T>();
    LocalTensor<T> x1Local = inputQueueX1.AllocTensor<T>();
    LocalTensor<T> x2Local = inputQueueX2.AllocTensor<T>();
    const int64_t offset = progress * ubLength_;
    if (currentNum * sizeof(T) % 32 == 0) {
        DataCopy(inputLocal, inputGMX[offset], static_cast<uint32_t>(currentNum));
        DataCopy(x1Local, inputGMX1[offset], static_cast<uint32_t>(currentNum));
        DataCopy(x2Local, inputGMX2[offset], static_cast<uint32_t>(currentNum));
    } else {
        // 尾块按实际字节数搬运，避免读取输入范围以外的数据。
        DataCopyExtParams copyParams{1, static_cast<uint32_t>(currentNum * sizeof(T)), 0, 0, 0};
        DataCopyPadExtParams<T> padParams{false, 0, 0, 0};
        DataCopyPad(inputLocal, inputGMX[offset], copyParams, padParams);
        DataCopyPad(x1Local, inputGMX1[offset], copyParams, padParams);
        DataCopyPad(x2Local, inputGMX2[offset], copyParams, padParams);
    }
    inputQueueX.EnQue<T>(inputLocal);
    inputQueueX1.EnQue<T>(x1Local);
    inputQueueX2.EnQue<T>(x2Local);
}

template <typename T>
__aicore__ inline void Addcmul<T>::Compute(int64_t currentNum)
{
    LocalTensor<T> inputLocal = inputQueueX.DeQue<T>();
    LocalTensor<T> x1Local = inputQueueX1.DeQue<T>();
    LocalTensor<T> x2Local = inputQueueX2.DeQue<T>();
    LocalTensor<T> yLocal = outputQueueY.AllocTensor<T>();
    const uint32_t count = static_cast<uint32_t>(currentNum);
    if constexpr (sizeof(T) == sizeof(half)) {
        // half 输入先提升为 float；乘法、缩放、加法完成后仅舍入一次。
        LocalTensor<float> inputFloat = floatInputBuffer.Get<float>();
        LocalTensor<float> x1Float = floatX1Buffer.Get<float>();
        LocalTensor<float> x2Float = floatX2Buffer.Get<float>();
        Cast(inputFloat, inputLocal, RoundMode::CAST_NONE, count);
        Cast(x1Float, x1Local, RoundMode::CAST_NONE, count);
        Cast(x2Float, x2Local, RoundMode::CAST_NONE, count);
        Mul(x1Float, x1Float, x2Float, count);
        Muls(x1Float, x1Float, value_, count);
        Add(inputFloat, inputFloat, x1Float, count);
        Cast(yLocal, inputFloat, RoundMode::CAST_RINT, count);
    } else {
        // y = input + value * x1 * x2，逐元素计算。
        Mul(yLocal, x1Local, x2Local, count);
        Muls(yLocal, yLocal, value_, count);
        Add(yLocal, inputLocal, yLocal, count);
    }
    outputQueueY.EnQue<T>(yLocal);
    inputQueueX.FreeTensor(inputLocal);
    inputQueueX1.FreeTensor(x1Local);
    inputQueueX2.FreeTensor(x2Local);
}

template <typename T>
__aicore__ inline void Addcmul<T>::CopyOut(int64_t progress, int64_t currentNum)
{
    LocalTensor<T> yLocal = outputQueueY.DeQue<T>();
    const int64_t offset = progress * ubLength_;
    if (currentNum * sizeof(T) % 32 == 0) {
        DataCopy(outputGMY[offset], yLocal, static_cast<uint32_t>(currentNum));
    } else {
        // 尾块只回写有效字节，避免覆盖输出范围以外的数据。
        DataCopyExtParams copyParams{1, static_cast<uint32_t>(currentNum * sizeof(T)), 0, 0, 0};
        DataCopyPad(outputGMY[offset], yLocal, copyParams);
    }
    outputQueueY.FreeTensor(yLocal);
}

template <typename T>
__aicore__ inline void Addcmul<T>::Process()
{
    if (blockLength_ == 0) {
        return;
    }
    const int64_t tileCount = (blockLength_ + ubLength_ - 1) / ubLength_;
    for (int64_t progress = 0; progress < tileCount; ++progress) {
        const int64_t remaining = blockLength_ - progress * ubLength_;
        const int64_t currentNum = remaining < ubLength_ ? remaining : ubLength_;
        // 三路输入均入队后再计算，输出搬运完成后复用队列缓冲。
        CopyIn(progress, currentNum);
        Compute(currentNum);
        CopyOut(progress, currentNum);
    }
}

} // namespace NsAddcmul
#endif // ADDCMUL_H
