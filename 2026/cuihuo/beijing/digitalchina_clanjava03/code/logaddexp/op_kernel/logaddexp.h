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
    //两路输入队列VECIN，一路输出队列VECOUT，临时计算TBuf；BUFFER_NUM=2双缓冲
    AscendC::TQue<AscendC::QuePosition::VECIN, BUFFER_NUM> inputQueueX;
    AscendC::TQue<AscendC::QuePosition::VECIN, BUFFER_NUM> inputQueueY;
    AscendC::TQue<AscendC::QuePosition::VECOUT, BUFFER_NUM> outputQueueZ;
    AscendC::TBuf<AscendC::QuePosition::VECCALC> tmpBuf;

    // GM全局张量，记录输入输出全局内存地址 
    AscendC::GlobalTensor<T> xGm;
    AscendC::GlobalTensor<T> yGm;
    AscendC::GlobalTensor<T> zGm;

    // 每核处理块长度、ub分块长度
    int64_t blockLength_;
    int64_t ubLength_;
};

// Init：绑定三块 GM 张量并初始化 UB 队列（Double Buffer）
template <typename T>
__aicore__ inline void Logaddexp<T>::Init(GM_ADDR x, GM_ADDR y, GM_ADDR z, const LogaddexpTilingData* tilingData)
{
    int64_t remainderLength = tilingData->totalNum - tilingData->blockFactor * AscendC::GetBlockIdx();
    blockLength_ = (remainderLength > tilingData->blockFactor) ? tilingData->blockFactor : remainderLength;
    blockLength_ = (blockLength_ > 0) ? blockLength_ : 0;
    ubLength_ = tilingData->ubFactor;

    //1.绑定GM全局内存地址，当前核的起始偏移
    int64_t blockOffset = AscendC::GetBlockIdx() * tilingData->blockFactor;
    xGm.SetGlobalBuffer((__gm__ T*)x + blockOffset, blockLength_);
    yGm.SetGlobalBuffer((__gm__ T*)y + blockOffset, blockLength_);
    zGm.SetGlobalBuffer((__gm__ T*)z + blockOffset, blockLength_);

    //2.pipe给队列分配UB内存，双缓冲BUFFER_NUM=2；tmpBuf分配临时计算内存
    pipe.InitBuffer(inputQueueX, BUFFER_NUM, ubLength_ * sizeof(T));
    pipe.InitBuffer(inputQueueY, BUFFER_NUM, ubLength_ * sizeof(T));
    pipe.InitBuffer(outputQueueZ, BUFFER_NUM, ubLength_ * sizeof(T));
    pipe.InitBuffer(tmpBuf, ubLength_ * sizeof(T));

}

// CopyIn：同时搬入 x 与 y 的当前 tile
template <typename T>
__aicore__ inline void Logaddexp<T>::CopyIn(int64_t progress, int64_t currentNum)
{
    AscendC::LocalTensor<T> xLocal = inputQueueX.AllocTensor<T>();
    AscendC::LocalTensor<T> yLocal = inputQueueY.AllocTensor<T>();
    //计算本块在GM中的偏移 progress*ubLength_，搬运currentNum个有效元素
    int64_t gmOffset = progress * ubLength_;
    // 尾部 tile 的有效字节数可能不是 32B 整数倍，普通 DataCopy 会按 32B 向上
    // 取整搬运，导致 GM 越界读/写；这里用 DataCopyPad 按字节精确搬运（blockLen 单位 Byte）
    AscendC::DataCopyExtParams copyParams(1, static_cast<uint32_t>(currentNum * sizeof(T)), 0, 0, 0);
    AscendC::DataCopyPadExtParams<T> padParams;
    AscendC::DataCopyPad(xLocal, xGm[gmOffset], copyParams, padParams);
    AscendC::DataCopyPad(yLocal, yGm[gmOffset], copyParams, padParams);

    //入队，交给Compute流水
    inputQueueX.EnQue<T>(xLocal);
    inputQueueY.EnQue<T>(yLocal);
}

// Compute：m + ln(1 + exp(-|x - y|))
//   只计算 currentNum 个有效元素，尾块多余位置不参与回拷
template <typename T>
__aicore__ inline void Logaddexp<T>::Compute(int64_t currentNum)
{
    AscendC::LocalTensor<T> xLocal = inputQueueX.DeQue<T>();
    AscendC::LocalTensor<T> yLocal = inputQueueY.DeQue<T>();
    AscendC::LocalTensor<T> zLocal = outputQueueZ.AllocTensor<T>();
    AscendC::LocalTensor<T> tmp = tmpBuf.Get<T>();

    // 1.d = abs(x‑y)
    AscendC::Sub(tmp, xLocal, yLocal, currentNum);
    AscendC::Abs(tmp, tmp, currentNum);
    // 2.t = exp(-d)（无原生 Neg，用 Muls 乘 -1 取负）
    AscendC::Muls(tmp, tmp, static_cast<T>(-1), currentNum);
    AscendC::Exp(tmp, tmp, currentNum);
    // 3.log1p(t) = ln(1+t)（内核无原生 log1p，展开实现）
    AscendC::Adds(tmp, tmp, static_cast<T>(1), currentNum);
    AscendC::Ln(tmp, tmp, currentNum);
    //4.m = max(x,y)
    AscendC::Max(zLocal, xLocal, yLocal, currentNum);
    //5.结果 z = m + log1p(exp(-abs(x‑y)))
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
    int64_t gmOffset = progress * ubLength_;
    // UB → GM，只写 currentNum 个有效元素，避免尾块 32B 对齐时的越界写
    AscendC::DataCopyExtParams copyParams(1, static_cast<uint32_t>(currentNum * sizeof(T)), 0, 0, 0);
    AscendC::DataCopyPad(zGm[gmOffset], zLocal, copyParams);
    //释放LocalTensor资源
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
#endif