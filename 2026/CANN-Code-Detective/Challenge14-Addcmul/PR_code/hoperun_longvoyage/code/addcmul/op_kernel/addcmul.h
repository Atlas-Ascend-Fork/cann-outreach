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
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueueInput;
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueueX1;
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueueX2;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outputQueueY;

    // fp16/bf16 升精度中间缓冲（float32 计算，保证与参考精度一致）
    TBuf<TPosition::VECCALC> floatBufInput;
    TBuf<TPosition::VECCALC> floatBufX1;
    TBuf<TPosition::VECCALC> floatBufX2;

    GlobalTensor<T> inputGMInput;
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
    const int64_t blockIdx = static_cast<int64_t>(AscendC::GetBlockIdx());
    const int64_t blockFactor = tilingData->blockFactor;
    const int64_t totalNum = tilingData->totalNum;

    // 多核切分：第 blockIdx 个核负责 [blockIdx * blockFactor, ...) 区间，
    // 最后一个核按剩余元素数截断，避免越界
    blockLength_ = totalNum - blockIdx * blockFactor;
    if (blockLength_ > blockFactor) {
        blockLength_ = blockFactor;
    }
    if (blockLength_ < 0) {
        blockLength_ = 0;
    }

    ubLength_ = tilingData->ubFactor;
    if (ubLength_ <= 0) {
        ubLength_ = 16;  // 兜底，正常由 tiling 保证为正且 32B 对齐
    }
    value_ = tilingData->value;

    const int64_t startOffset = blockIdx * blockFactor;
    inputGMInput.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(input) + startOffset, blockLength_);
    inputGMX1.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x1) + startOffset, blockLength_);
    inputGMX2.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x2) + startOffset, blockLength_);
    outputGMY.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(y) + startOffset, blockLength_);

    if (blockLength_ > 0) {
        const int64_t ubBytes = ubLength_ * static_cast<int64_t>(sizeof(T));
        pipe.InitBuffer(inputQueueInput, BUFFER_NUM, ubBytes);
        pipe.InitBuffer(inputQueueX1, BUFFER_NUM, ubBytes);
        pipe.InitBuffer(inputQueueX2, BUFFER_NUM, ubBytes);
        pipe.InitBuffer(outputQueueY, BUFFER_NUM, ubBytes);
        if constexpr (sizeof(T) != sizeof(float)) {
            const int64_t fBytes = ubLength_ * static_cast<int64_t>(sizeof(float));
            pipe.InitBuffer(floatBufInput, fBytes);
            pipe.InitBuffer(floatBufX1, fBytes);
            pipe.InitBuffer(floatBufX2, fBytes);
        }
    }
}

template <typename T>
__aicore__ inline void Addcmul<T>::CopyIn(int64_t progress, int64_t currentNum)
{
    constexpr int64_t alignElem = 32 / static_cast<int64_t>(sizeof(T));
    const bool aligned = (progress % alignElem == 0) && (currentNum % alignElem == 0);

    LocalTensor<T> inputLocal = inputQueueInput.AllocTensor<T>();
    LocalTensor<T> x1Local = inputQueueX1.AllocTensor<T>();
    LocalTensor<T> x2Local = inputQueueX2.AllocTensor<T>();

    if (aligned) {
        DataCopy(inputLocal, inputGMInput[progress], static_cast<uint32_t>(currentNum));
        DataCopy(x1Local, inputGMX1[progress], static_cast<uint32_t>(currentNum));
        DataCopy(x2Local, inputGMX2[progress], static_cast<uint32_t>(currentNum));
    } else {
        // 尾块非 32B 对齐时使用 DataCopyPad，只搬运实际元素
        DataCopyExtParams copyParams{1, static_cast<uint32_t>(currentNum * static_cast<int64_t>(sizeof(T))),
                                     0, 0, 0};
        DataCopyPadExtParams<T> padParams{false, 0, 0, static_cast<T>(0)};
        DataCopyPad(inputLocal, inputGMInput[progress], copyParams, padParams);
        DataCopyPad(x1Local, inputGMX1[progress], copyParams, padParams);
        DataCopyPad(x2Local, inputGMX2[progress], copyParams, padParams);
    }

    inputQueueInput.EnQue(inputLocal);
    inputQueueX1.EnQue(x1Local);
    inputQueueX2.EnQue(x2Local);
}

template <typename T>
__aicore__ inline void Addcmul<T>::Compute(int64_t currentNum)
{
    const int32_t count = static_cast<int32_t>(currentNum);
    LocalTensor<T> inputLocal = inputQueueInput.DeQue<T>();
    LocalTensor<T> x1Local = inputQueueX1.DeQue<T>();
    LocalTensor<T> x2Local = inputQueueX2.DeQue<T>();
    LocalTensor<T> yLocal = outputQueueY.AllocTensor<T>();

    // y = input + value * x1 * x2
    if constexpr (sizeof(T) == sizeof(float)) {
        Muls(x1Local, x1Local, value_, count);   // x1 = value * x1
        Mul(x1Local, x1Local, x2Local, count);   // x1 = value * x1 * x2
        Add(yLocal, inputLocal, x1Local, count); // y = input + value * x1 * x2
    } else {
        // fp16/bf16 升到 float32 计算后再转回，避免低精度乘法误差超出容差
        LocalTensor<float> inputF = floatBufInput.Get<float>();
        LocalTensor<float> x1F = floatBufX1.Get<float>();
        LocalTensor<float> x2F = floatBufX2.Get<float>();
        Cast(inputF, inputLocal, RoundMode::CAST_NONE, count);
        Cast(x1F, x1Local, RoundMode::CAST_NONE, count);
        Cast(x2F, x2Local, RoundMode::CAST_NONE, count);
        Muls(x1F, x1F, value_, count);
        Mul(x1F, x1F, x2F, count);
        Add(inputF, inputF, x1F, count);
        Cast(yLocal, inputF, RoundMode::CAST_RINT, count);
    }

    outputQueueY.EnQue(yLocal);
    inputQueueInput.FreeTensor(inputLocal);
    inputQueueX1.FreeTensor(x1Local);
    inputQueueX2.FreeTensor(x2Local);
}

template <typename T>
__aicore__ inline void Addcmul<T>::CopyOut(int64_t progress, int64_t currentNum)
{
    LocalTensor<T> yLocal = outputQueueY.DeQue<T>();
    constexpr int64_t alignElem = 32 / static_cast<int64_t>(sizeof(T));
    if ((progress % alignElem == 0) && (currentNum % alignElem == 0)) {
        DataCopy(outputGMY[progress], yLocal, static_cast<uint32_t>(currentNum));
    } else {
        DataCopyExtParams copyParams{1, static_cast<uint32_t>(currentNum * static_cast<int64_t>(sizeof(T))),
                                     0, 0, 0};
        DataCopyPad(outputGMY[progress], yLocal, copyParams);
    }
    outputQueueY.FreeTensor(yLocal);
}

template <typename T>
__aicore__ inline void Addcmul<T>::Process()
{
    if (blockLength_ <= 0) {
        return;
    }
    int64_t offset = 0;
    while (offset < blockLength_) {
        int64_t currentNum = blockLength_ - offset;
        if (currentNum > ubLength_) {
            currentNum = ubLength_;
        }
        CopyIn(offset, currentNum);
        Compute(currentNum);
        CopyOut(offset, currentNum);
        offset += currentNum;
    }
}

} // namespace NsAddcmul
#endif // ADDCMUL_H
