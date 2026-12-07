/*!
 * \file logaddexp.h
 * \brief Logaddexp 算子 kernel 类定义
 *
 * 计算稳定形式的逐元素 logaddexp:
 *   m = max(x, y)
 *   z = m + log1p(exp(-|x - y|))
 * 实现上以内核无原生 log1p 的方式展开:
 *   d = |x - y|; t = exp(-d); z = m + ln(1 + t)
 */

#ifndef LOGADDEXP_H
#define LOGADDEXP_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "logaddexp_tiling_data.h"
#include "logaddexp_tiling_key.h"

namespace NsLogaddexp {

using namespace AscendC;

constexpr int32_t BUFFER_NUM = 2;
constexpr int64_t ALIGN_BYTES = 32;

template <typename T>
class Logaddexp {
public:
    __aicore__ inline Logaddexp(){};

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, GM_ADDR z, const LogaddexpTilingData* tilingData);
    __aicore__ inline void Process();

private:
    __aicore__ inline void CopyIn(int64_t progress, int64_t currentNum);
    __aicore__ inline void CopyOut(int64_t progress, int64_t currentNum);
    __aicore__ inline void Compute(int64_t currentNum);

private:
    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueueX;
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueueY;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outputQueueZ;
    TBuf<TPosition::VECCALC> tmpBuf;

    GlobalTensor<T> inputGMX;
    GlobalTensor<T> inputGMY;
    GlobalTensor<T> outputGMZ;

    int64_t blockLength_ = 0;
    int64_t ubLength_ = 0;
};

// Init：绑定三块 GM 张量并初始化 UB 队列（Double Buffer）
template <typename T>
__aicore__ inline void Logaddexp<T>::Init(GM_ADDR x, GM_ADDR y, GM_ADDR z, const LogaddexpTilingData* tilingData)
{
    int64_t remainderLength = tilingData->totalNum - tilingData->blockFactor * AscendC::GetBlockIdx();
    blockLength_ = (remainderLength > tilingData->blockFactor) ? tilingData->blockFactor : remainderLength;
    if (blockLength_ < 0) {
        blockLength_ = 0;
    }
    ubLength_ = tilingData->ubFactor;

    // 每个核负责的 GM 起始地址 = 基址 + blockFactor * blockIdx
    int64_t blockOffset = tilingData->blockFactor * static_cast<int64_t>(AscendC::GetBlockIdx());
    inputGMX.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x) + blockOffset, blockLength_);
    inputGMY.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(y) + blockOffset, blockLength_);
    outputGMZ.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(z) + blockOffset, blockLength_);

    // UB 分配：x / y / z 三个队列各 BUFFER_NUM 块，临时 Tensor 一块
    if (ubLength_ > 0) {
        uint32_t ubBytes = static_cast<uint32_t>(ubLength_ * static_cast<int64_t>(sizeof(T)));
        pipe.InitBuffer(inputQueueX, BUFFER_NUM, ubBytes);
        pipe.InitBuffer(inputQueueY, BUFFER_NUM, ubBytes);
        pipe.InitBuffer(outputQueueZ, BUFFER_NUM, ubBytes);
        pipe.InitBuffer(tmpBuf, ubBytes);
    }
}

// CopyIn：同时搬入 x 与 y 的当前 tile
template <typename T>
__aicore__ inline void Logaddexp<T>::CopyIn(int64_t progress, int64_t currentNum)
{
    AscendC::LocalTensor<T> xLocal = inputQueueX.AllocTensor<T>();
    AscendC::LocalTensor<T> yLocal = inputQueueY.AllocTensor<T>();

    int64_t gmOffset = progress * ubLength_;
    int64_t curBytes = currentNum * static_cast<int64_t>(sizeof(T));
    if (curBytes % ALIGN_BYTES == 0) {
        // 32B 对齐块：走连续 DataCopy 快路径
        AscendC::DataCopy(xLocal, inputGMX[gmOffset], static_cast<uint32_t>(currentNum));
        AscendC::DataCopy(yLocal, inputGMY[gmOffset], static_cast<uint32_t>(currentNum));
    } else {
        // 非对齐尾块：DataCopyPad 按字节搬运，避免 32B 截断丢数据
        AscendC::DataCopyExtParams copyParams{1, static_cast<uint32_t>(curBytes), 0, 0, 0};
        AscendC::DataCopyPadExtParams<T> padParams{false, 0, 0, static_cast<T>(0)};
        AscendC::DataCopyPad(xLocal, inputGMX[gmOffset], copyParams, padParams);
        AscendC::DataCopyPad(yLocal, inputGMY[gmOffset], copyParams, padParams);
    }

    inputQueueX.EnQue(xLocal);
    inputQueueY.EnQue(yLocal);
}

// Compute：m + ln(1 + exp(-|x - y|))
//   计算长度按 32 字节对齐，多余部分在 buffer 内，CopyOut 只回拷有效元素
template <typename T>
__aicore__ inline void Logaddexp<T>::Compute(int64_t currentNum)
{
    AscendC::LocalTensor<T> xLocal = inputQueueX.DeQue<T>();
    AscendC::LocalTensor<T> yLocal = inputQueueY.DeQue<T>();
    AscendC::LocalTensor<T> zLocal = outputQueueZ.AllocTensor<T>();
    AscendC::LocalTensor<T> tmp = tmpBuf.Get<T>();

    // m = max(x, y)
    AscendC::Max(zLocal, xLocal, yLocal, currentNum);
    // d = |x - y| = max(x, y) - min(x, y)
    AscendC::Sub(tmp, xLocal, yLocal, currentNum);
    AscendC::Abs(tmp, tmp, currentNum);
    // t = exp(-d)
    AscendC::Muls(tmp, tmp, static_cast<T>(-1), currentNum);
    AscendC::Exp(tmp, tmp, currentNum);
    // ln(1 + t)
    AscendC::Adds(tmp, tmp, static_cast<T>(1), currentNum);
    AscendC::Ln(tmp, tmp, currentNum);
    // z = m + ln(1 + t)
    AscendC::Add(zLocal, zLocal, tmp, currentNum);

    outputQueueZ.EnQue<T>(zLocal);
    inputQueueX.FreeTensor(xLocal);
    inputQueueY.FreeTensor(yLocal);
}

// CopyOut：只回拷有效元素 currentNum
template <typename T>
__aicore__ inline void Logaddexp<T>::CopyOut(int64_t progress, int64_t currentNum)
{
    AscendC::LocalTensor<T> zLocal = outputQueueZ.DeQue<T>();
    AscendC::DataCopyParams copyParams;

    int64_t gmOffset = progress * ubLength_;
    int64_t curBytes = currentNum * static_cast<int64_t>(sizeof(T));
    if (curBytes % ALIGN_BYTES == 0) {
        copyParams.blockCount = 1;
        copyParams.blockLen = static_cast<uint16_t>(curBytes / ALIGN_BYTES);
        copyParams.srcStride = 0;
        copyParams.dstStride = 0;
        AscendC::DataCopy(outputGMZ[gmOffset], zLocal, copyParams);
    } else {
        AscendC::DataCopyExtParams padCopyParams{1, static_cast<uint32_t>(curBytes), 0, 0, 0};
        AscendC::DataCopyPad(outputGMZ[gmOffset], zLocal, padCopyParams);
    }
    outputQueueZ.FreeTensor(zLocal);
}

// Process：按 ubLength_ 切块循环；最后一块用剩余元素数，避免尾块越界
template <typename T>
__aicore__ inline void Logaddexp<T>::Process()
{
    int64_t loopCount = (blockLength_ + ubLength_ - 1) / ubLength_;
    for (int64_t i = 0; i < loopCount; i++) {
        int64_t currentNum = (i == (loopCount - 1)) ? (blockLength_ - ubLength_ * i) : ubLength_;
        CopyIn(i, currentNum);
        Compute(currentNum);
        CopyOut(i, currentNum);
    }
}

} // namespace NsLogaddexp
#endif // LOGADDEXP_H