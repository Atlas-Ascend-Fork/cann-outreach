/*!
 * \file clip_by_value.h
 * \brief ClipByValue 算子 kernel 类定义
 *
 * 计算公式：y = max(min(x, clip_value_max), clip_value_min)
 * 三输入结构（复习挑战 14）：三条 VECIN 队列的 CopyIn 编排、三路 GM 按核切分；
 * 连续两次裁剪（复习挑战 13）：Min 上界 + Max 下界，输出 Tensor 复用为中间结果，无需 TBuf
 */

#ifndef CLIP_BY_VALUE_H
#define CLIP_BY_VALUE_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "clip_by_value_tiling_data.h"
#include "clip_by_value_tiling_key.h"

namespace NsClipByValue {

using namespace AscendC;

constexpr int32_t BUFFER_NUM = 2;
// 单次 UB 计算分块上限：三条输入双缓冲队列 + 一条输出双缓冲队列，
// 按 float32 预算最多占用 4*2*4096 = 128KB，预留一半 UB 余量
constexpr int64_t MAX_UB_CHUNK = 4096;
// MTE 搬运的地址与长度对齐要求（字节）
constexpr int64_t COPY_ALIGN_BYTES = 32;
// 逐元素计算分块对齐粒度（兼容 Duplicate 广播整块，按 1 字节元素 256B）
constexpr int64_t CMP_ALIGN_ELEMS = 256;

template <typename T>
class ClipByValue {
public:
    __aicore__ inline ClipByValue(){};

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR clip_value_min, GM_ADDR clip_value_max, GM_ADDR y,
                                const ClipByValueTilingData* tilingData);
    __aicore__ inline void Process();

private:
    __aicore__ inline void CopyIn(int64_t progress, int64_t currentNum);
    __aicore__ inline void CopyOut(int64_t progress, int64_t currentNum);
    __aicore__ inline void Compute(int64_t currentNum);
    // 判断本段 GM 访问（起始地址与长度）是否满足 DataCopy 的 32B 对齐要求
    __aicore__ inline bool IsGmAligned(int64_t gmOffset, int64_t currentNum) const;
    // 队列搬运：对齐走 DataCopy 快路径，非对齐回退 DataCopyPad；标量输入直接展开为向量
    __aicore__ inline void CopyQueueTensor(TQue<QuePosition::VECIN, BUFFER_NUM>& queue, LocalTensor<T>& local,
                                           GlobalTensor<T>& gm, int64_t gmOffset, int64_t currentNum,
                                           int64_t alignedNum, bool isScalar);

private:
    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueueX;     // 输入 x
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueueMin;   // 输入 clip_value_min
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueueMax;   // 输入 clip_value_max
    TQue<QuePosition::VECOUT, BUFFER_NUM> outputQueueY;   // 输出 y（复用为中间结果，无需 TBuf）

    GlobalTensor<T> inputGMX;
    GlobalTensor<T> inputGMMin;
    GlobalTensor<T> inputGMMax;
    GlobalTensor<T> outputGMY;

    bool minIsScalar_ = false;     // clip_value_min 标量广播
    bool maxIsScalar_ = false;     // clip_value_max 标量广播
    int64_t coreStartOffset_ = 0;  // 本核在全局数据中的起始偏移
    int64_t blockLength_ = 0;      // 本核需要处理的元素数量
    int64_t ubLength_ = 0;         // 实际每次 UB 循环处理的元素数量，不超过 MAX_UB_CHUNK
};

// 判断本段 GM 访问（起始地址与长度）是否满足 DataCopy 的 32B 对齐要求
template <typename T>
__aicore__ inline bool ClipByValue<T>::IsGmAligned(int64_t gmOffset, int64_t currentNum) const
{
    return gmOffset * static_cast<int64_t>(sizeof(T)) % COPY_ALIGN_BYTES == 0 &&
           currentNum * static_cast<int64_t>(sizeof(T)) % COPY_ALIGN_BYTES == 0;
}

// ClipByValue 算子核函数实现：CopyIn -> Compute -> CopyOut 三段式流水
template <typename T>
__aicore__ inline void ClipByValue<T>::Init(GM_ADDR x, GM_ADDR clip_value_min, GM_ADDR clip_value_max, GM_ADDR y,
                                            const ClipByValueTilingData* tilingData)
{
    // 标量广播语义标记（clip_value_min/max 为标量时对所有元素生效）
    minIsScalar_ = tilingData->minIsScalar != 0;
    maxIsScalar_ = tilingData->maxIsScalar != 0;

    inputGMX.SetGlobalBuffer((__gm__ T*)x);
    inputGMMin.SetGlobalBuffer((__gm__ T*)clip_value_min);
    inputGMMax.SetGlobalBuffer((__gm__ T*)clip_value_max);
    outputGMY.SetGlobalBuffer((__gm__ T*)y);

    // 多核数据切分：三个输入与一个输出均按 GetBlockIdx() 计算本核起始偏移
    coreStartOffset_ = static_cast<int64_t>(AscendC::GetBlockIdx()) * tilingData->blockFactor;
    if (coreStartOffset_ >= tilingData->totalNum) {
        // 尾核无数据需要处理
        blockLength_ = 0;
        return;
    }
    int64_t remainNum = tilingData->totalNum - coreStartOffset_;
    blockLength_ = remainNum < tilingData->blockFactor ? remainNum : tilingData->blockFactor;

    if (tilingData->ubFactor > 0) {
        // 分块向上取整到 256 元素粒度，不超过 MAX_UB_CHUNK
        int64_t rawChunk = tilingData->ubFactor < MAX_UB_CHUNK ? tilingData->ubFactor : MAX_UB_CHUNK;
        ubLength_ = (rawChunk + CMP_ALIGN_ELEMS - 1) / CMP_ALIGN_ELEMS * CMP_ALIGN_ELEMS;
        // 三条 VECIN 双缓冲输入队列 + 一条 VECOUT 双缓冲输出队列
        pipe.InitBuffer(inputQueueX, BUFFER_NUM, ubLength_ * sizeof(T));
        pipe.InitBuffer(inputQueueMin, BUFFER_NUM, ubLength_ * sizeof(T));
        pipe.InitBuffer(inputQueueMax, BUFFER_NUM, ubLength_ * sizeof(T));
        pipe.InitBuffer(outputQueueY, BUFFER_NUM, ubLength_ * sizeof(T));
    }
}

// 队列搬运：对齐走 DataCopy 快路径，非对齐回退 DataCopyPad；标量输入直接展开为向量
template <typename T>
__aicore__ inline void ClipByValue<T>::CopyQueueTensor(TQue<QuePosition::VECIN, BUFFER_NUM>& queue,
                                                        LocalTensor<T>& local, GlobalTensor<T>& gm,
                                                        int64_t gmOffset, int64_t currentNum,
                                                        int64_t alignedNum, bool isScalar)
{
    if (isScalar) {
        // 标量广播：读取 GM 首元素并广播成整个分块（标量对所有元素生效）
        T scalarValue = gm.GetValue(0);
        AscendC::Duplicate(local, scalarValue, static_cast<uint32_t>(alignedNum));
        queue.EnQue(local);
        return;
    }
    if (IsGmAligned(gmOffset, currentNum)) {
        DataCopy(local, gm[gmOffset], static_cast<uint32_t>(currentNum));
    } else {
        DataCopyExtParams copyParams;
        copyParams.blockCount = 1;
        copyParams.blockLen = static_cast<uint32_t>(currentNum * sizeof(T));
        copyParams.srcStride = 0;
        copyParams.dstStride = 0;
        DataCopyPadExtParams<T> padParams{true, 0, 0, 0};
        DataCopyPad(local, gm[gmOffset], copyParams, padParams);
    }
    queue.EnQue(local);
}

template <typename T>
__aicore__ inline void ClipByValue<T>::CopyIn(int64_t progress, int64_t currentNum)
{
    // 三条 VECIN 队列的搬运编排：各队列独立 AllocTensor -> 搬运/广播 -> EnQue
    LocalTensor<T> xLocal = inputQueueX.AllocTensor<T>();
    LocalTensor<T> minLocal = inputQueueMin.AllocTensor<T>();
    LocalTensor<T> maxLocal = inputQueueMax.AllocTensor<T>();
    int64_t gmOffset = coreStartOffset_ + progress * ubLength_;
    // 计算 count 按 256 元素对齐（Duplicate 广播的整块粒度；多算部分不写出）
    int64_t alignedNum = (currentNum + CMP_ALIGN_ELEMS - 1) / CMP_ALIGN_ELEMS * CMP_ALIGN_ELEMS;

    if (IsGmAligned(gmOffset, currentNum)) {
        // 对齐时走 DataCopy 快路径
        DataCopy(xLocal, inputGMX[gmOffset], static_cast<uint32_t>(currentNum));
    } else {
        // 未对齐时回退 DataCopyPad，保证任意形状/偏移下的正确性
        DataCopyExtParams copyParams;
        copyParams.blockCount = 1;
        copyParams.blockLen = static_cast<uint32_t>(currentNum * sizeof(T));
        copyParams.srcStride = 0;
        copyParams.dstStride = 0;
        DataCopyPadExtParams<T> padParams{true, 0, 0, 0};
        DataCopyPad(xLocal, inputGMX[gmOffset], copyParams, padParams);
    }
    inputQueueX.EnQue(xLocal);

    CopyQueueTensor(inputQueueMin, minLocal, inputGMMin, gmOffset, currentNum, alignedNum, minIsScalar_);
    CopyQueueTensor(inputQueueMax, maxLocal, inputGMMax, gmOffset, currentNum, alignedNum, maxIsScalar_);
}

template <typename T>
__aicore__ inline void ClipByValue<T>::Compute(int64_t currentNum)
{
    LocalTensor<T> xLocal = inputQueueX.DeQue<T>();
    LocalTensor<T> minLocal = inputQueueMin.DeQue<T>();
    LocalTensor<T> maxLocal = inputQueueMax.DeQue<T>();
    LocalTensor<T> yLocal = outputQueueY.AllocTensor<T>();
    // 计算 count 按 256 元素对齐（多算部分不写出，仅影响中间计算）
    int64_t alignedNum = (currentNum + CMP_ALIGN_ELEMS - 1) / CMP_ALIGN_ELEMS * CMP_ALIGN_ELEMS;

    // 连续两次裁剪：y = max(min(x, clip_value_max), clip_value_min)
    // 输出 Tensor 复用为中间结果，无需临时 TBuf
    AscendC::Min(yLocal, xLocal, maxLocal, static_cast<uint32_t>(alignedNum));  // y = min(x, max) 上界裁剪
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Max(yLocal, yLocal, minLocal, static_cast<uint32_t>(alignedNum));  // y = max(y, min) 下界裁剪

    outputQueueY.EnQue<T>(yLocal);
    inputQueueX.FreeTensor(xLocal);
    inputQueueMin.FreeTensor(minLocal);
    inputQueueMax.FreeTensor(maxLocal);
}

template <typename T>
__aicore__ inline void ClipByValue<T>::CopyOut(int64_t progress, int64_t currentNum)
{
    LocalTensor<T> yLocal = outputQueueY.DeQue<T>();
    int64_t gmOffset = coreStartOffset_ + progress * ubLength_;
    if (IsGmAligned(gmOffset, currentNum)) {
        DataCopy(outputGMY[gmOffset], yLocal, static_cast<uint32_t>(currentNum));
    } else {
        DataCopyExtParams copyParams;
        copyParams.blockCount = 1;
        copyParams.blockLen = static_cast<uint32_t>(currentNum * sizeof(T));
        copyParams.srcStride = 0;
        copyParams.dstStride = 0;
        DataCopyPad(outputGMY[gmOffset], yLocal, copyParams);
    }
    outputQueueY.FreeTensor(yLocal);
}

template <typename T>
__aicore__ inline void ClipByValue<T>::Process()
{
    if (blockLength_ <= 0 || ubLength_ <= 0) {
        return;
    }
    // 按 ubLength_ 分块处理本核数据，尾块长度可能小于 ubLength_；双缓冲流水：相邻循环的 CopyIn 与 CopyOut 交替并行
    int64_t loopCount = (blockLength_ + ubLength_ - 1) / ubLength_;
    for (int64_t i = 0; i < loopCount; i++) {
        int64_t remainNum = blockLength_ - i * ubLength_;
        int64_t currentNum = remainNum < ubLength_ ? remainNum : ubLength_;
        CopyIn(i, currentNum);
        Compute(currentNum);
        CopyOut(i, currentNum);
    }
}

} // namespace NsClipByValue
#endif // CLIP_BY_VALUE_H
