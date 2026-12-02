/*!
 * \file abs.h
 * \brief Abs 算子 kernel 类定义
 *
 * Abs: y[i] = |x[i]|
 * Elementwise 算子，按核切分 + UB 分块：
 *   - 单块场景（每核数据一次搬完，本题 shape 即此路径）：不用 TQue，
 *     直接用 TBuf + 事件同步，去掉队列出入队的标量开销；
 *   - 多块场景（大 shape）：TQue 双缓冲流水，Overlap MTE2 / V / MTE3。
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
constexpr int64_t ALIGN_BYTES = 32;

template <typename T>
class Abs {
public:
    __aicore__ inline Abs(){};

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, const AbsTilingData* tilingData);
    __aicore__ inline void Process();

private:
    __aicore__ inline void ProcessSingle();
    __aicore__ inline void ProcessMulti();
    __aicore__ inline void CopyIn(int64_t offset, int64_t currentNum);
    __aicore__ inline void CopyOut(int64_t offset, int64_t currentNum);
    __aicore__ inline void Compute(int64_t currentNum);
    __aicore__ inline void CopyInLocal(int64_t offset, int64_t currentNum, const LocalTensor<T>& xLocal);
    __aicore__ inline void CopyOutLocal(int64_t offset, int64_t currentNum, const LocalTensor<T>& yLocal);

private:
    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueueX;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outputQueueY;
    TBuf<QuePosition::VECCALC> calcBufX;

    GlobalTensor<T> inputGMX;
    GlobalTensor<T> outputGMY;

    int64_t blockLength_ = 0;
    int64_t ubLength_ = 0;
};

template <typename T>
__aicore__ inline void Abs<T>::Init(GM_ADDR x, GM_ADDR y, const AbsTilingData* tilingData)
{
    const int64_t blockIdx = static_cast<int64_t>(AscendC::GetBlockIdx());
    const int64_t gmOffset = tilingData->blockFactor * blockIdx;
    int64_t remainder = tilingData->totalNum - gmOffset;
    if (remainder < 0) {
        remainder = 0;
    }
    blockLength_ = (remainder > tilingData->blockFactor) ? tilingData->blockFactor : remainder;
    if (blockLength_ <= 0) {
        return;
    }

    ubLength_ = tilingData->ubFactor;
    if (ubLength_ <= 0) {
        ubLength_ = blockLength_;
    }

    inputGMX.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x) + gmOffset, blockLength_);
    outputGMY.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(y) + gmOffset, blockLength_);

    if (blockLength_ <= ubLength_) {
        // 单块：只申请一块 UB 做原地 Abs，省掉队列管理与第二块 buffer
        const int64_t alignNum = ALIGN_BYTES / static_cast<int64_t>(sizeof(T));
        const int64_t bufLen = ((blockLength_ + alignNum - 1) / alignNum) * alignNum;
        pipe.InitBuffer(calcBufX, bufLen * static_cast<int64_t>(sizeof(T)));
    } else {
        pipe.InitBuffer(inputQueueX, BUFFER_NUM, ubLength_ * static_cast<int64_t>(sizeof(T)));
        pipe.InitBuffer(outputQueueY, BUFFER_NUM, ubLength_ * static_cast<int64_t>(sizeof(T)));
    }
}

template <typename T>
__aicore__ inline void Abs<T>::CopyInLocal(int64_t offset, int64_t currentNum, const LocalTensor<T>& xLocal)
{
    // 32B 对齐走 DataCopy，否则用 DataCopyPad 兼容尾块（按位与替代取模，避免标量除法）
    if (((currentNum * static_cast<int64_t>(sizeof(T))) & (ALIGN_BYTES - 1)) == 0) {
        AscendC::DataCopy(xLocal, inputGMX[offset], static_cast<uint32_t>(currentNum));
    } else {
        AscendC::DataCopyExtParams copyParams;
        copyParams.blockCount = 1;
        copyParams.blockLen = static_cast<uint32_t>(currentNum * sizeof(T));
        copyParams.srcStride = 0;
        copyParams.dstStride = 0;
        copyParams.rsv = 0;
        AscendC::DataCopyPad(xLocal, inputGMX[offset], copyParams, {false, 0, 0, static_cast<T>(0)});
    }
}

template <typename T>
__aicore__ inline void Abs<T>::CopyOutLocal(int64_t offset, int64_t currentNum, const LocalTensor<T>& yLocal)
{
    if (((currentNum * static_cast<int64_t>(sizeof(T))) & (ALIGN_BYTES - 1)) == 0) {
        AscendC::DataCopy(outputGMY[offset], yLocal, static_cast<uint32_t>(currentNum));
    } else {
        AscendC::DataCopyExtParams copyParams;
        copyParams.blockCount = 1;
        copyParams.blockLen = static_cast<uint32_t>(currentNum * sizeof(T));
        copyParams.srcStride = 0;
        copyParams.dstStride = 0;
        copyParams.rsv = 0;
        AscendC::DataCopyPad(outputGMY[offset], yLocal, copyParams);
    }
}

template <typename T>
__aicore__ inline void Abs<T>::ProcessSingle()
{
    LocalTensor<T> xLocal = calcBufX.Get<T>();

    CopyInLocal(0, blockLength_, xLocal);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);

    // 原地计算，省一块 UB
    AscendC::Abs(xLocal, xLocal, static_cast<int32_t>(blockLength_));

    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
    CopyOutLocal(0, blockLength_, xLocal);
}

template <typename T>
__aicore__ inline void Abs<T>::CopyIn(int64_t offset, int64_t currentNum)
{
    LocalTensor<T> xLocal = inputQueueX.template AllocTensor<T>();
    CopyInLocal(offset, currentNum, xLocal);
    inputQueueX.template EnQue<T>(xLocal);
}

template <typename T>
__aicore__ inline void Abs<T>::Compute(int64_t currentNum)
{
    LocalTensor<T> xLocal = inputQueueX.template DeQue<T>();
    LocalTensor<T> yLocal = outputQueueY.template AllocTensor<T>();
    AscendC::Abs(yLocal, xLocal, static_cast<int32_t>(currentNum));
    outputQueueY.template EnQue<T>(yLocal);
    inputQueueX.FreeTensor(xLocal);
}

template <typename T>
__aicore__ inline void Abs<T>::CopyOut(int64_t offset, int64_t currentNum)
{
    LocalTensor<T> yLocal = outputQueueY.template DeQue<T>();
    CopyOutLocal(offset, currentNum, yLocal);
    outputQueueY.FreeTensor(yLocal);
}

template <typename T>
__aicore__ inline void Abs<T>::ProcessMulti()
{
    const int64_t loopCount = (blockLength_ + ubLength_ - 1) / ubLength_;
    for (int64_t i = 0; i < loopCount; ++i) {
        const int64_t offset = i * ubLength_;
        const int64_t currentNum = (i == (loopCount - 1)) ? (blockLength_ - offset) : ubLength_;
        CopyIn(offset, currentNum);
        Compute(currentNum);
        CopyOut(offset, currentNum);
    }
}

template <typename T>
__aicore__ inline void Abs<T>::Process()
{
    if (blockLength_ <= 0) {
        return;
    }
    if (blockLength_ <= ubLength_) {
        ProcessSingle();
    } else {
        ProcessMulti();
    }
}

} // namespace NsAbs
#endif // ABS_H
