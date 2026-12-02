/*!
 * \file sqrt.h
 * \brief Sqrt 算子 kernel 类定义
 */

#ifndef SQRT_H
#define SQRT_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "sqrt_tiling_data.h"
#include "sqrt_tiling_key.h"

namespace NsSqrt {

using namespace AscendC;

constexpr int32_t BUFFER_NUM = 2;

template <typename T>
class Sqrt {
public:
    __aicore__ inline Sqrt(){};

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, const SqrtTilingData* tilingData);
    __aicore__ inline void Process();

private:
    __aicore__ inline void CopyIn(int64_t progress, int64_t currentNum);
    __aicore__ inline void CopyOut(int64_t progress, int64_t currentNum);
    __aicore__ inline void Compute(int64_t currentNum);

private:
    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueueX;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outputQueueY;

    GlobalTensor<T> inputGMX;
    GlobalTensor<T> outputGMY;

    int64_t blockLength_ = 0;
    int64_t ubLength_ = 0;
};

// TODO: 实现具体的 kernel 逻辑

template <typename T>
__aicore__ inline void Sqrt<T>::Init(
    GM_ADDR x, GM_ADDR y,
    const SqrtTilingData* tilingData)
{
    int64_t coreIdx = AscendC::GetBlockIdx();

    // 当前核在 GM 中的起始位置
    int64_t offset = coreIdx * tilingData->blockFactor;

    // 计算当前核实际需要处理的元素数量
    int64_t remaining = tilingData->totalNum - offset;

    if (remaining <= 0) {
        blockLength_ = 0;
        return;
    }

    blockLength_ = remaining < tilingData->blockFactor
                       ? remaining
                       : tilingData->blockFactor;

    // 限制单次 UB 处理长度，避免 UT 设置过大
    ubLength_ = tilingData->ubFactor;
    if (ubLength_ <= 0 || ubLength_ > 2048) {
        ubLength_ = 2048;
    }

    // 设置 GM 起始地址
    inputGMX.SetGlobalBuffer(
        (__gm__ T*)x + offset, blockLength_);

    outputGMY.SetGlobalBuffer(
        (__gm__ T*)y + offset, blockLength_);

    // 初始化双缓冲队列
    pipe.InitBuffer(
        inputQueueX, BUFFER_NUM,
        ubLength_ * sizeof(T));

    pipe.InitBuffer(
        outputQueueY, BUFFER_NUM,
        ubLength_ * sizeof(T));
}



template <typename T>
__aicore__ inline void Sqrt<T>::CopyIn(
    int64_t progress, int64_t currentNum)
{
    LocalTensor<T> xLocal =
        inputQueueX.AllocTensor<T>();

    DataCopy(
        xLocal,
        inputGMX[progress],
        static_cast<uint32_t>(currentNum));

    inputQueueX.EnQue(xLocal);
}



template <typename T>
__aicore__ inline void Sqrt<T>::Compute(
    int64_t currentNum)
{
    LocalTensor<T> xLocal =
        inputQueueX.DeQue<T>();

    LocalTensor<T> yLocal =
        outputQueueY.AllocTensor<T>();

    // 执行向量平方根计算
    AscendC::Sqrt(
        yLocal,
        xLocal,
        static_cast<int32_t>(currentNum));

    outputQueueY.EnQue(yLocal);

    inputQueueX.FreeTensor(xLocal);
}



template <typename T>
__aicore__ inline void Sqrt<T>::CopyOut(
    int64_t progress, int64_t currentNum)
{
    LocalTensor<T> yLocal =
        outputQueueY.DeQue<T>();

    DataCopy(
        outputGMY[progress],
        yLocal,
        static_cast<uint32_t>(currentNum));

    outputQueueY.FreeTensor(yLocal);
}



template <typename T>
__aicore__ inline void Sqrt<T>::Process()
{
    if (blockLength_ <= 0) {
        return;
    }

    for (int64_t offset = 0;
         offset < blockLength_;
         offset += ubLength_) {

        // 处理最后一块可能不足 ubLength_ 的情况
        int64_t remaining = blockLength_ - offset;
        int64_t currentNum =
            remaining < ubLength_ ? remaining : ubLength_;

        CopyIn(offset, currentNum);
        Compute(currentNum);
        CopyOut(offset, currentNum);
    }
}


} // namespace NsSqrt
#endif // SQRT_H
