/*!
 * \file addcmul.h
 * \brief Addcmul 算子 kernel 类定义
 *
 * 语义：y = input + value * x1 * x2（逐元素，无广播）
 * 数据流：CopyIn(GM->UB) -> Compute -> CopyOut(UB->GM)
 * 非对齐/尾块统一使用 DataCopyPad；每个核按 blockFactor 切分，核内按 ubFactor 分块循环。
 *
 * 运算顺序与 PyTorch addcmul 保持一致（aten 的 addcmul kernel 为 `self + alpha * t1 * t2`，左结合，
 * 即先算 `value * x1` 再乘 `x2`）：`tmpA = value * x1` -> `tmpB = tmpA * x2` -> `y = input + tmpB`。
 * 若改为先算 `x1 * x2` 再乘 `value`，在大动态范围/极小 value 时会出现 `value * inf`（如 value=0 时
 * `0*inf=NaN`）的中间溢出，偏离原生语义与 float64 golden。
 * fp16 分支保持纯 half 计算（误差仅来自 3 次舍入），实测满足 P16；提升 fp32 会增大 UB 预算，未采用。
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
    TBuf<TPosition::VECCALC> tmpBufA;
    TBuf<TPosition::VECCALC> tmpBufB;

    GlobalTensor<T> inputGMInput;
    GlobalTensor<T> inputGMX1;
    GlobalTensor<T> inputGMX2;
    GlobalTensor<T> outputGMY;

    int64_t blockLength_ = 0;
    int64_t ubLength_ = 0;
    float value_ = 0.0f;
};

template <typename T>
__aicore__ inline void Addcmul<T>::Init(GM_ADDR input, GM_ADDR x1, GM_ADDR x2, GM_ADDR y,
                                        const AddcmulTilingData* tilingData)
{
    const int64_t blockIdx = static_cast<int64_t>(GetBlockIdx());
    const int64_t offset = tilingData->blockFactor * blockIdx;
    const int64_t remainder = tilingData->totalNum - offset;
    blockLength_ = (remainder > tilingData->blockFactor) ? tilingData->blockFactor : remainder;
    if (blockLength_ < 0) {
        blockLength_ = 0;
    }
    ubLength_ = tilingData->ubFactor;
    value_ = tilingData->value;
    if (blockLength_ <= 0) {
        // 空 tensor 或 blockIdx 超出有效核：本核无数据，不初始化 UB/Queue，Process 直接返回。
        return;
    }
    inputGMInput.SetGlobalBuffer((__gm__ T*)input + offset, blockLength_);
    inputGMX1.SetGlobalBuffer((__gm__ T*)x1 + offset, blockLength_);
    inputGMX2.SetGlobalBuffer((__gm__ T*)x2 + offset, blockLength_);
    outputGMY.SetGlobalBuffer((__gm__ T*)y + offset, blockLength_);

    pipe.InitBuffer(inputQueueInput, BUFFER_NUM, ubLength_ * sizeof(T));
    pipe.InitBuffer(inputQueueX1, BUFFER_NUM, ubLength_ * sizeof(T));
    pipe.InitBuffer(inputQueueX2, BUFFER_NUM, ubLength_ * sizeof(T));
    pipe.InitBuffer(outputQueueY, BUFFER_NUM, ubLength_ * sizeof(T));
    pipe.InitBuffer(tmpBufA, ubLength_ * sizeof(T));
    pipe.InitBuffer(tmpBufB, ubLength_ * sizeof(T));
}

template <typename T>
__aicore__ inline void Addcmul<T>::CopyIn(int64_t progress, int64_t currentNum)
{
    LocalTensor<T> inputLocal = inputQueueInput.template AllocTensor<T>();
    LocalTensor<T> x1Local = inputQueueX1.template AllocTensor<T>();
    LocalTensor<T> x2Local = inputQueueX2.template AllocTensor<T>();
    DataCopyExtParams copyParams{1, static_cast<uint32_t>(currentNum * sizeof(T)), 0, 0, 0};
    const DataCopyPadExtParams<T> padParams{false, 0, 0, 0};
    DataCopyPad(inputLocal, inputGMInput[progress * ubLength_], copyParams, padParams);
    DataCopyPad(x1Local, inputGMX1[progress * ubLength_], copyParams, padParams);
    DataCopyPad(x2Local, inputGMX2[progress * ubLength_], copyParams, padParams);
    inputQueueInput.EnQue(inputLocal);
    inputQueueX1.EnQue(x1Local);
    inputQueueX2.EnQue(x2Local);
}

template <typename T>
__aicore__ inline void Addcmul<T>::Compute(int64_t currentNum)
{
    LocalTensor<T> inputLocal = inputQueueInput.template DeQue<T>();
    LocalTensor<T> x1Local = inputQueueX1.template DeQue<T>();
    LocalTensor<T> x2Local = inputQueueX2.template DeQue<T>();
    LocalTensor<T> yLocal = outputQueueY.template AllocTensor<T>();
    LocalTensor<T> tmpA = tmpBufA.Get<T>();
    LocalTensor<T> tmpB = tmpBufB.Get<T>();

    const uint32_t count = static_cast<uint32_t>(currentNum);
    // 与 PyTorch addcmul 同序（`self + alpha * t1 * t2`，左结合）：先缩放 x1，再乘 x2，最后加 input。
    // 两个独立临时缓冲避免 src/dst 完全重叠带来的实现依赖：
    //   tmpA = value * x1; tmpB = tmpA * x2; y = input + tmpB
    Muls(tmpA, x1Local, static_cast<T>(value_), count);
    Mul(tmpB, tmpA, x2Local, count);
    Add(yLocal, inputLocal, tmpB, count);

    outputQueueY.EnQue(yLocal);
    inputQueueInput.FreeTensor(inputLocal);
    inputQueueX1.FreeTensor(x1Local);
    inputQueueX2.FreeTensor(x2Local);
}

template <typename T>
__aicore__ inline void Addcmul<T>::CopyOut(int64_t progress, int64_t currentNum)
{
    LocalTensor<T> yLocal = outputQueueY.template DeQue<T>();
    DataCopyExtParams copyParams{1, static_cast<uint32_t>(currentNum * sizeof(T)), 0, 0, 0};
    DataCopyPad(outputGMY[progress * ubLength_], yLocal, copyParams);
    outputQueueY.FreeTensor(yLocal);
}

template <typename T>
__aicore__ inline void Addcmul<T>::Process()
{
    if (blockLength_ <= 0 || ubLength_ <= 0) {
        return;
    }
    const int64_t loopCount = (blockLength_ + ubLength_ - 1) / ubLength_;
    for (int64_t i = 0; i < loopCount; ++i) {
        const int64_t currentNum = (i == (loopCount - 1)) ? (blockLength_ - ubLength_ * i) : ubLength_;
        CopyIn(i, currentNum);
        Compute(currentNum);
        CopyOut(i, currentNum);
    }
}

} // namespace NsAddcmul
#endif // ADDCMUL_H
