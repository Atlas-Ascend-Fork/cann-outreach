/*!
 * \file logaddexp.h
 * \brief Logaddexp 算子 kernel 类定义
 *
 * 数值稳定实现（避免直接 exp(x)/exp(y) 上溢）：
 *   m = max(x, y)
 *   z = m + ln(1 + exp(min(x, y) - m))
 * 其中 min(x, y) - m = -|x - y| <= 0，指数项恒在 (0, 1]，不会上溢。
 *
 * UB 复用：
 *   x / y 走两个 VECIN 队列、z 走一个 VECOUT 队列，均为双缓冲。
 *   Compute 里 y 缓冲写完 max 之后即被原地复用为临时 buffer（min/sub/exp/ln），
 *   因此不再单独申请 TBuf：UB buffer 数由 7 降到 6，单次 UB 分块可放大约 1/6，
 *   相同数据量下 UB 循环次数、DMA 启动次数和队列同步次数同步减少。
 */

#ifndef LOGADDEXP_H
#define LOGADDEXP_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "logaddexp_tiling_data.h"
#include "logaddexp_tiling_key.h"

namespace NsLogaddexp {

using namespace AscendC;

// x/y/z 三个队列各双缓冲；y 的缓冲在 Compute 中复用为临时 buffer，故不再单独占缓冲
constexpr int32_t BUFFER_NUM = 2;
constexpr int64_t DMA_ALIGN_BYTES = 32;

template <typename T>
class Logaddexp {
public:
    __aicore__ inline Logaddexp(){};

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, GM_ADDR z, const LogaddexpTilingData* tilingData);
    __aicore__ inline void Process();

private:
    __aicore__ inline void CopyIn(int64_t progress, int64_t currentNum, bool aligned);
    __aicore__ inline void Compute(int64_t currentNum);
    __aicore__ inline void CopyOut(int64_t progress, int64_t currentNum, bool aligned);
    __aicore__ inline bool IsByteAligned(int64_t currentNum) const
    {
        return (currentNum * static_cast<int64_t>(sizeof(T))) % DMA_ALIGN_BYTES == 0;
    }

private:
    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueueX;
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueueY;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outputQueueZ;

    GlobalTensor<T> inputGMX;
    GlobalTensor<T> inputGMY;
    GlobalTensor<T> outputGMZ;

    int64_t coreOffset_ = 0;  // 当前核在全局数据中的起始下标
    int64_t coreLength_ = 0;  // 当前核负责的元素个数
    int64_t ubLength_ = 0;    // 单次 UB 迭代处理的元素个数
};

template <typename T>
__aicore__ inline void Logaddexp<T>::Init(GM_ADDR x, GM_ADDR y, GM_ADDR z, const LogaddexpTilingData* tilingData)
{
    const int64_t totalNum = tilingData->totalNum;
    coreOffset_ = static_cast<int64_t>(GetBlockIdx()) * tilingData->blockFactor;
    if (coreOffset_ >= totalNum) {
        return;
    }
    const int64_t remain = totalNum - coreOffset_;
    coreLength_ = (remain < tilingData->blockFactor) ? remain : tilingData->blockFactor;
    ubLength_ = tilingData->ubFactor;
    if (coreLength_ <= 0 || ubLength_ <= 0) {
        return;
    }

    const uint32_t bufElementNum = static_cast<uint32_t>(totalNum);
    inputGMX.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x), bufElementNum);
    inputGMY.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(y), bufElementNum);
    outputGMZ.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(z), bufElementNum);

    const uint32_t bufSize = static_cast<uint32_t>(ubLength_ * sizeof(T));
    pipe.InitBuffer(inputQueueX, BUFFER_NUM, bufSize);
    pipe.InitBuffer(inputQueueY, BUFFER_NUM, bufSize);
    pipe.InitBuffer(outputQueueZ, BUFFER_NUM, bufSize);
}

template <typename T>
__aicore__ inline void Logaddexp<T>::CopyIn(int64_t progress, int64_t currentNum, bool aligned)
{
    LocalTensor<T> xLocal = inputQueueX.AllocTensor<T>();
    LocalTensor<T> yLocal = inputQueueY.AllocTensor<T>();
    const int64_t offset = coreOffset_ + progress * ubLength_;
    if (aligned) {
        DataCopy(xLocal, inputGMX[offset], static_cast<uint32_t>(currentNum));
        DataCopy(yLocal, inputGMY[offset], static_cast<uint32_t>(currentNum));
    } else {
        DataCopyExtParams copyParams{1, static_cast<uint32_t>(currentNum * sizeof(T)), 0, 0, 0};
        DataCopyPadExtParams<T> padParams{false, 0, 0, 0};
        DataCopyPad(xLocal, inputGMX[offset], copyParams, padParams);
        DataCopyPad(yLocal, inputGMY[offset], copyParams, padParams);
    }
    inputQueueX.EnQue(xLocal);
    inputQueueY.EnQue(yLocal);
}

template <typename T>
__aicore__ inline void Logaddexp<T>::Compute(int64_t currentNum)
{
    LocalTensor<T> xLocal = inputQueueX.DeQue<T>();
    LocalTensor<T> yLocal = inputQueueY.DeQue<T>();
    LocalTensor<T> zLocal = outputQueueZ.AllocTensor<T>();
    const int32_t count = static_cast<int32_t>(currentNum);

    // z = max + ln(1 + exp(-|x - y|))，其中 min - max == -|x - y|
    // 这里把 y 缓冲复用为临时 buffer：算出 max 后 y 不再需要原值
    Max(zLocal, xLocal, yLocal, count);
    Min(yLocal, xLocal, yLocal, count);
    Sub(yLocal, yLocal, zLocal, count);
    Exp(yLocal, yLocal, count);
    Adds(yLocal, yLocal, static_cast<T>(1), count);
    Ln(yLocal, yLocal, count);
    Add(zLocal, zLocal, yLocal, count);

    inputQueueX.FreeTensor(xLocal);
    inputQueueY.FreeTensor(yLocal);
    outputQueueZ.EnQue<T>(zLocal);
}

template <typename T>
__aicore__ inline void Logaddexp<T>::CopyOut(int64_t progress, int64_t currentNum, bool aligned)
{
    LocalTensor<T> zLocal = outputQueueZ.DeQue<T>();
    const int64_t offset = coreOffset_ + progress * ubLength_;
    if (aligned) {
        DataCopy(outputGMZ[offset], zLocal, static_cast<uint32_t>(currentNum));
    } else {
        DataCopyExtParams copyParams{1, static_cast<uint32_t>(currentNum * sizeof(T)), 0, 0, 0};
        DataCopyPad(outputGMZ[offset], zLocal, copyParams);
    }
    outputQueueZ.FreeTensor(zLocal);
}

template <typename T>
__aicore__ inline void Logaddexp<T>::Process()
{
    if (coreLength_ <= 0 || ubLength_ <= 0) {
        return;
    }
    const int64_t fullTiles = coreLength_ / ubLength_;
    const int64_t tail = coreLength_ - fullTiles * ubLength_;
    const int64_t tileCount = fullTiles + ((tail > 0) ? 1 : 0);
    const bool tailAligned = (tail > 0) ? IsByteAligned(tail) : true;

    // 预取流水：先把第 0 块搬进来，之后每轮在「计算当前块」之前就把「下一块」搬入。
    // 这样 MTE2 搬运与 Vector 计算真正重叠：计算期间 DMA 不空转，标量线程只在
    // 等向量结果和等搬运完成时短暂阻塞。整块搬运恒走 DataCopy，尾块才判断对齐。
    const bool firstFull = (fullTiles > 0);
    CopyIn(0, firstFull ? ubLength_ : tail, firstFull ? true : tailAligned);
    for (int64_t i = 0; i < tileCount; ++i) {
        const int64_t next = i + 1;
        if (next < tileCount) {
            const bool nextFull = (next < fullTiles);
            CopyIn(next, nextFull ? ubLength_ : tail, nextFull ? true : tailAligned);
        }
        const bool curFull = (i < fullTiles);
        const int64_t curNum = curFull ? ubLength_ : tail;
        Compute(curNum);
        CopyOut(i, curNum, curFull ? true : tailAligned);
    }
}

} // namespace NsLogaddexp
#endif // LOGADDEXP_H
