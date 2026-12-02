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
constexpr int64_t UB_BLOCK_BYTES = 32;

// GM->UB: 对齐长度用 DataCopy，非对齐尾块用 DataCopyPad，避免越界/丢数
template <typename T>
__aicore__ inline void CopyGmToUb(const LocalTensor<T>& dst, const GlobalTensor<T>& src, int64_t count)
{
    if ((count * static_cast<int64_t>(sizeof(T))) % UB_BLOCK_BYTES == 0) {
        DataCopy(dst, src, count);
        return;
    }
    DataCopyExtParams copyParams{1, static_cast<uint32_t>(count * sizeof(T)), 0, 0, 0};
    DataCopyPadExtParams<T> padParams{false, 0, 0, 0};
    DataCopyPad(dst, src, copyParams, padParams);
}

// UB->GM: 对齐长度用 DataCopy，非对齐尾块用 DataCopyPad
template <typename T>
__aicore__ inline void CopyUbToGm(const GlobalTensor<T>& dst, const LocalTensor<T>& src, int64_t count)
{
    if ((count * static_cast<int64_t>(sizeof(T))) % UB_BLOCK_BYTES == 0) {
        DataCopy(dst, src, count);
        return;
    }
    DataCopyExtParams copyParams{1, static_cast<uint32_t>(count * sizeof(T)), 0, 0, 0};
    DataCopyPad(dst, src, copyParams);
}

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
// 三路输入队列 + 一路输出队列（双缓冲流水）
TQue<QuePosition::VECIN, BUFFER_NUM> inputQueueX;
TQue<QuePosition::VECIN, BUFFER_NUM> inputQueueX1;
TQue<QuePosition::VECIN, BUFFER_NUM> inputQueueX2;
TQue<QuePosition::VECOUT, BUFFER_NUM> outputQueueY;
// 三路输入 GM + 一路输出 GM
GlobalTensor<T> inputGMX;
GlobalTensor<T> inputGMX1;
GlobalTensor<T> inputGMX2;
GlobalTensor<T> outputGMY;
// 半精度(half/bfloat16)分支提升 float 计算用的临时 buffer
TBuf<QuePosition::VECCALC> calcBufA;
TBuf<QuePosition::VECCALC> calcBufB;
int64_t blockLength_ = 0;
int64_t ubLength_ = 0;
float value_ = 1.0f;
};

template <typename T>
__aicore__ inline void Addcmul<T>::Init(GM_ADDR input, GM_ADDR x1, GM_ADDR x2, GM_ADDR y, const AddcmulTilingData* tilingData)
{
    // 按 blockIdx 切分本核负责的连续数据段
    int64_t blockIdx = static_cast<int64_t>(GetBlockIdx());
    int64_t offset = blockIdx * tilingData->blockFactor;
    blockLength_ = tilingData->totalNum - offset;
    if (blockLength_ > tilingData->blockFactor) {
        blockLength_ = tilingData->blockFactor;
    }
    if (blockLength_ < 0) {
        blockLength_ = 0;
    }
    ubLength_ = tilingData->ubFactor;
    value_ = tilingData->value;

    // 设置各路 GM 的基址（含本核偏移）
    inputGMX.SetGlobalBuffer((__gm__ T*)input + offset, blockLength_);
    inputGMX1.SetGlobalBuffer((__gm__ T*)x1 + offset, blockLength_);
    inputGMX2.SetGlobalBuffer((__gm__ T*)x2 + offset, blockLength_);
    outputGMY.SetGlobalBuffer((__gm__ T*)y + offset, blockLength_);

    // 初始化队列 buffer
    pipe.InitBuffer(inputQueueX, BUFFER_NUM, ubLength_ * sizeof(T));
    pipe.InitBuffer(inputQueueX1, BUFFER_NUM, ubLength_ * sizeof(T));
    pipe.InitBuffer(inputQueueX2, BUFFER_NUM, ubLength_ * sizeof(T));
    pipe.InitBuffer(outputQueueY, BUFFER_NUM, ubLength_ * sizeof(T));

    // 半精度分支：分配两个 float 临时 buffer，用于提升精度计算
    if constexpr (sizeof(T) < sizeof(float)) {
        pipe.InitBuffer(calcBufA, ubLength_ * sizeof(float));
        pipe.InitBuffer(calcBufB, ubLength_ * sizeof(float));
    }
}

template <typename T>
__aicore__ inline void Addcmul<T>::CopyIn(int64_t progress, int64_t currentNum)
{
    LocalTensor<T> inputLocal = inputQueueX.AllocTensor<T>();
    LocalTensor<T> x1Local = inputQueueX1.AllocTensor<T>();
    LocalTensor<T> x2Local = inputQueueX2.AllocTensor<T>();
    CopyGmToUb(inputLocal, inputGMX[progress], currentNum);
    CopyGmToUb(x1Local, inputGMX1[progress], currentNum);
    CopyGmToUb(x2Local, inputGMX2[progress], currentNum);
    inputQueueX.EnQue(inputLocal);
    inputQueueX1.EnQue(x1Local);
    inputQueueX2.EnQue(x2Local);
}

template <typename T>
__aicore__ inline void Addcmul<T>::Compute(int64_t currentNum)
{
    LocalTensor<T> inputLocal = inputQueueX.DeQue<T>();
    LocalTensor<T> x1Local = inputQueueX1.DeQue<T>();
    LocalTensor<T> x2Local = inputQueueX2.DeQue<T>();
    LocalTensor<T> yLocal = outputQueueY.AllocTensor<T>();

    uint32_t count = static_cast<uint32_t>(currentNum);
    if constexpr (sizeof(T) == sizeof(float)) {
        // float32 分支：直接向量化乘加，用输出 tensor 原地累加，无需临时 buffer
        Mul(yLocal, x1Local, x2Local, count);    // y = x1 * x2
        Muls(yLocal, yLocal, value_, count);     // y = value * x1 * x2
        Add(yLocal, inputLocal, yLocal, count);  // y = input + value * x1 * x2
    } else {
        // 半精度分支：先 cast 到 float 计算，再 cast 回对应精度，避免精度损失
        LocalTensor<float> f1 = calcBufA.Get<float>();
        LocalTensor<float> f2 = calcBufB.Get<float>();
        Cast(f1, x1Local, RoundMode::CAST_NONE, count);   // f1 = x1
        Cast(f2, x2Local, RoundMode::CAST_NONE, count);   // f2 = x2
        Mul(f1, f1, f2, count);                           // f1 = x1 * x2
        Muls(f1, f1, value_, count);                      // f1 = value * x1 * x2
        Cast(f2, inputLocal, RoundMode::CAST_NONE, count);// f2 = input
        Add(f1, f2, f1, count);                           // f1 = input + value*x1*x2
        Cast(yLocal, f1, RoundMode::CAST_NONE, count);    // y = cast(f1)
    }

    inputQueueX.FreeTensor(inputLocal);
    inputQueueX1.FreeTensor(x1Local);
    inputQueueX2.FreeTensor(x2Local);
    outputQueueY.EnQue(yLocal);
}

template <typename T>
__aicore__ inline void Addcmul<T>::CopyOut(int64_t progress, int64_t currentNum)
{
    LocalTensor<T> yLocal = outputQueueY.DeQue<T>();
    CopyUbToGm(outputGMY[progress], yLocal, currentNum);
    outputQueueY.FreeTensor(yLocal);
}

template <typename T>
__aicore__ inline void Addcmul<T>::Process()
{
    if (ubLength_ <= 0) {
        return;
    }
    int64_t loopCount = (blockLength_ + ubLength_ - 1) / ubLength_;
    for (int64_t i = 0; i < loopCount; ++i) {
        int64_t progress = i * ubLength_;
        int64_t currentNum = ubLength_;
        if (progress + currentNum > blockLength_) {
            currentNum = blockLength_ - progress;
        }
        CopyIn(progress, currentNum);
        Compute(currentNum);
        CopyOut(progress, currentNum);
    }
}
} // namespace NsAddcmul
#endif // ADDCMUL_H
