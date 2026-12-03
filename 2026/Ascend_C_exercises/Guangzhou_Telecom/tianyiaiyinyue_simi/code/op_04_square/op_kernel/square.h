/*!
 * \file square.h
 * \brief Square 算子 kernel 类定义
 */

#ifndef SQUARE_H
#define SQUARE_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "square_tiling_data.h"
#include "square_tiling_key.h"

namespace NsSquare {

using namespace AscendC;

constexpr int32_t BUFFER_NUM = 2;
constexpr int64_t ALIGN_BYTES = 32;

template <typename T>
class Square {
public:
    __aicore__ inline Square(){};

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, const SquareTilingData* tilingData, TPipe* pipeIn);
    __aicore__ inline void Process();

private:
    __aicore__ inline void CopyIn(int64_t progress, int64_t currentNum);
    __aicore__ inline void CopyOut(int64_t progress, int64_t currentNum);
    __aicore__ inline void Compute(int64_t currentNum);

private:
    TPipe* pipe = nullptr;
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueueX;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outputQueueY;

    GlobalTensor<T> inputGMX;
    GlobalTensor<T> outputGMY;

    int64_t blockLength_ = 0;
    int64_t ubLength_ = 0;
};

template <typename T>
__aicore__ inline void Square<T>::Init(
    GM_ADDR x, GM_ADDR y, const SquareTilingData* tilingData, TPipe* pipeIn)
{
    pipe = pipeIn;
    int64_t blockIdx = AscendC::GetBlockIdx();
    int64_t remainderLength = tilingData->totalNum - tilingData->blockFactor * blockIdx;
    blockLength_ = (remainderLength > tilingData->blockFactor) ? tilingData->blockFactor : remainderLength;
    if (blockLength_ < 0) {
        blockLength_ = 0;
    }
    ubLength_ = tilingData->ubFactor;
    if (ubLength_ <= 0) {
        return;
    }

    inputGMX.SetGlobalBuffer((__gm__ T*)x + tilingData->blockFactor * blockIdx, blockLength_);
    outputGMY.SetGlobalBuffer((__gm__ T*)y + tilingData->blockFactor * blockIdx, blockLength_);

    // 每核只有 1 个 tile 时无法形成跨块流水，单缓冲即可，省去多余的缓冲与同步开销
    int64_t loopCount = (blockLength_ + ubLength_ - 1) / ubLength_;
    int32_t bufNum = (loopCount > 1) ? BUFFER_NUM : 1;
    pipe->InitBuffer(inputQueueX, bufNum, ubLength_ * sizeof(T));
    pipe->InitBuffer(outputQueueY, bufNum, ubLength_ * sizeof(T));
}

template <typename T>
__aicore__ inline void Square<T>::CopyIn(int64_t progress, int64_t currentNum)
{
    AscendC::LocalTensor<T> xLocal = inputQueueX.template AllocTensor<T>();
    int64_t offset = progress * ubLength_;
    constexpr int64_t alignElem = ALIGN_BYTES / static_cast<int64_t>(sizeof(T));
    int64_t alignedNum = currentNum - (currentNum % alignElem);

    // 32B 对齐的主体走 DataCopy；尾部残差 <32B 用标量搬运，
    // 避免 DataCopyPad 的固定下发开销（小/非对齐 shape 上实测可达数微秒）。
    if (alignedNum > 0) {
        AscendC::DataCopy(xLocal, inputGMX[offset], static_cast<uint32_t>(alignedNum));
    }
    if (alignedNum < currentNum) {
        for (int64_t i = alignedNum; i < currentNum; ++i) {
            xLocal.SetValue(
                static_cast<uint32_t>(i), inputGMX.GetValue(static_cast<uint32_t>(offset + i)));
        }
        // 标量写 UB 完成后，Vector 才能读取
        int32_t evtId = static_cast<int32_t>(pipe->FetchEventID(AscendC::HardEvent::S_V));
        AscendC::SetFlag<AscendC::HardEvent::S_V>(evtId);
        AscendC::WaitFlag<AscendC::HardEvent::S_V>(evtId);
    }
    inputQueueX.EnQue(xLocal);
}

template <typename T>
__aicore__ inline void Square<T>::Compute(int64_t currentNum)
{
    AscendC::LocalTensor<T> xLocal = inputQueueX.template DeQue<T>();
    AscendC::LocalTensor<T> yLocal = outputQueueY.template AllocTensor<T>();
    // y = x * x，同一源地址连乘
    AscendC::Mul(yLocal, xLocal, xLocal, static_cast<int32_t>(currentNum));
    outputQueueY.template EnQue<T>(yLocal);
    inputQueueX.FreeTensor(xLocal);
}

template <typename T>
__aicore__ inline void Square<T>::CopyOut(int64_t progress, int64_t currentNum)
{
    AscendC::LocalTensor<T> yLocal = outputQueueY.template DeQue<T>();
    int64_t offset = progress * ubLength_;
    constexpr int64_t alignElem = ALIGN_BYTES / static_cast<int64_t>(sizeof(T));
    int64_t alignedNum = currentNum - (currentNum % alignElem);
    bool hasTail = (alignedNum < currentNum);

    if (hasTail) {
        // Vector 计算完成（含结果可见）后，标量才能读取 UB 尾部
        int32_t evtId = static_cast<int32_t>(pipe->FetchEventID(AscendC::HardEvent::V_S));
        AscendC::SetFlag<AscendC::HardEvent::V_S>(evtId);
        AscendC::WaitFlag<AscendC::HardEvent::V_S>(evtId);
    }
    if (alignedNum > 0) {
        AscendC::DataCopy(outputGMY[offset], yLocal, static_cast<uint32_t>(alignedNum));
    }
    if (hasTail) {
        for (int64_t i = alignedNum; i < currentNum; ++i) {
            outputGMY.SetValue(
                static_cast<uint32_t>(offset + i), yLocal.GetValue(static_cast<uint32_t>(i)));
        }
    }
    outputQueueY.FreeTensor(yLocal);
}

template <typename T>
__aicore__ inline void Square<T>::Process()
{
    if (ubLength_ <= 0) {
        return;
    }
    int64_t loopCount = (blockLength_ + ubLength_ - 1) / ubLength_;
    if (loopCount <= 0) {
        return;
    }
    int64_t lastNum = blockLength_ - ubLength_ * (loopCount - 1);

    // 预取流水：先搬入 tile0；循环内先发起 tile(i+1) 的 MTE2，再计算 tile(i)、
    // 写回 tile(i)，使 MTE2 与 Vector/MTE3 在双缓冲下并行。
    CopyIn(0, (loopCount == 1) ? lastNum : ubLength_);
    for (int64_t i = 0; i < loopCount; i++) {
        if (i + 1 < loopCount) {
            int64_t nextNum = (i + 1 == loopCount - 1) ? lastNum : ubLength_;
            CopyIn(i + 1, nextNum);
        }
        int64_t currentNum = (i == (loopCount - 1)) ? lastNum : ubLength_;
        Compute(currentNum);
        CopyOut(i, currentNum);
    }
}

} // namespace NsSquare
#endif // SQUARE_H
