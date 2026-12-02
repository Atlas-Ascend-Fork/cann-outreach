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

__aicore__ inline int64_t GetBlockLength(const int64_t blockStart, const int64_t blockFactor,
                                         const int64_t totalNum)
{
    int64_t blockEnd = blockStart + blockFactor;
    if (blockEnd > totalNum) {
        blockEnd = totalNum;
    }
    return blockEnd > blockStart ? blockEnd - blockStart : 0;
}

template <typename T>
__aicore__ inline void Abs<T>::Init(GM_ADDR x, GM_ADDR y, const AbsTilingData* tilingData)
{
    int64_t blockIndex = static_cast<int64_t>(GetBlockIdx());
    int64_t blockStart = blockIndex * tilingData->blockFactor;
    blockLength_ = GetBlockLength(blockStart, tilingData->blockFactor, tilingData->totalNum);
    ubLength_ = tilingData->ubFactor > 0 ? tilingData->ubFactor : blockLength_;

    // 本核只处理自己那一段，指针整体偏移到区间起点
    inputGMX.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x) + blockStart);
    outputGMY.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(y) + blockStart);

    pipe.InitBuffer(inputQueueX, BUFFER_NUM, ubLength_ * sizeof(T));
    pipe.InitBuffer(outputQueueY, BUFFER_NUM, ubLength_ * sizeof(T));
}

template <typename T>
__aicore__ inline void Abs<T>::CopyIn(int64_t progress, int64_t currentNum)
{
    LocalTensor<T> xLocal = inputQueueX.AllocTensor<T>();
    // progress / currentNum 均为 UB block 的整数倍，走对齐搬运
    DataCopy(xLocal, inputGMX[progress], currentNum);
    inputQueueX.EnQue(xLocal);
}

template <typename T>
__aicore__ inline void Abs<T>::Compute(int64_t currentNum)
{
    LocalTensor<T> xLocal = inputQueueX.DeQue<T>();
    LocalTensor<T> yLocal = outputQueueY.AllocTensor<T>();

    AscendC::Abs(yLocal, xLocal, currentNum);

    outputQueueY.EnQue(yLocal);
    inputQueueX.FreeTensor(xLocal);
}

template <typename T>
__aicore__ inline void Abs<T>::CopyOut(int64_t progress, int64_t currentNum)
{
    LocalTensor<T> yLocal = outputQueueY.DeQue<T>();
    DataCopy(outputGMY[progress], yLocal, currentNum);
    outputQueueY.FreeTensor(yLocal);
}

template <typename T>
__aicore__ inline void Abs<T>::Process()
{
    if (blockLength_ <= 0) {   // 越界核直接退出
        return;
    }
    int64_t iterNum = (blockLength_ + ubLength_ - 1) / ubLength_;
    for (int64_t i = 0; i < iterNum; i++) {
        int64_t progress = i * ubLength_;
        int64_t currentNum = blockLength_ - progress;
        if (currentNum > ubLength_) {
            currentNum = ubLength_;
        }
        CopyIn(progress, currentNum);
        Compute(currentNum);
        CopyOut(progress, currentNum);
    }
}

} // namespace NsAbs
#endif // ABS_H
