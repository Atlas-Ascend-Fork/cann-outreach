/*!
 * \file abs.h
 * \brief Abs 算子 kernel 类定义
 */

#ifndef ABS_H
#define ABS_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "abs_tiling_data.h"
#include "abs_tiling_key.h"

namespace NsAbs {

using namespace AscendC;

constexpr int32_t BUFFER_NUM = 2;

template <typename T>
class Abs {
public:
    __aicore__ inline Abs(){};

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, const AbsTilingData* tilingData);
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
__aicore__ inline void Abs<T>::Init(GM_ADDR x, GM_ADDR y, const AbsTilingData* tilingData)
{
    // TODO: 实现 Init 逻辑
    blockLength_ = tilingData->blockFactor;
    ubLength_ = tilingData->ubFactor;


    const int64_t blockOffset =static_cast<int64_t>(GetBlockIdx()) * blockLength_;

    inputGMX.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x) + blockOffset,blockLength_);

    outputGMY.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(y) + blockOffset,blockLength_);

    // 输入和输出各有 BUFFER_NUM 个缓冲区。
    pipe.InitBuffer(
        inputQueueX,
        BUFFER_NUM,
        static_cast<uint32_t>(ubLength_ * sizeof(T)));

    pipe.InitBuffer(
        outputQueueY,
        BUFFER_NUM,
        static_cast<uint32_t>(ubLength_ * sizeof(T)));
}

template <typename T>
__aicore__ inline void Abs<T>::CopyIn(int64_t progress, int64_t currentNum)
{
    // TODO: 实现 CopyIn 逻辑
    LocalTensor<T> xLocal = inputQueueX.AllocTensor<T>();

    // 从全局内存读取当前批次输入。
    DataCopy(
        xLocal,
        inputGMX[progress],
        static_cast<uint32_t>(currentNum));

    inputQueueX.EnQue(xLocal);
}

template <typename T>
__aicore__ inline void Abs<T>::Compute(int64_t currentNum)
{
    // TODO: 实现 Compute 逻辑
     LocalTensor<T> xLocal = inputQueueX.DeQue<T>();
    LocalTensor<T> yLocal = outputQueueY.AllocTensor<T>();

    // Ascend C 向量指令：yLocal[i] = abs(xLocal[i])。
    AscendC::Abs(
        yLocal,
        xLocal,
        static_cast<uint32_t>(currentNum));

    inputQueueX.FreeTensor(xLocal);
    outputQueueY.EnQue(yLocal);
}

template <typename T>
__aicore__ inline void Abs<T>::CopyOut(int64_t progress, int64_t currentNum)
{
    // TODO: 实现 CopyOut 逻辑
     LocalTensor<T> yLocal = outputQueueY.DeQue<T>();

    // 将计算结果写回输出 GM。
    DataCopy(
        outputGMY[progress],
        yLocal,
        static_cast<uint32_t>(currentNum));

    outputQueueY.FreeTensor(yLocal);
}

template <typename T>
__aicore__ inline void Abs<T>::Process()
{
    // TODO: 实现 Process 逻辑
    int64_t progress = 0;

    // 输入可能大于 UB，所以分批循环处理。
    while (progress < blockLength_) {
        const int64_t remain = blockLength_ - progress;
        const int64_t currentNum =
            remain < ubLength_ ? remain : ubLength_;

        CopyIn(progress, currentNum);
        Compute(currentNum);
        CopyOut(progress, currentNum);

        progress += currentNum;
    }
}

} // namespace NsAbs
#endif // ABS_H
