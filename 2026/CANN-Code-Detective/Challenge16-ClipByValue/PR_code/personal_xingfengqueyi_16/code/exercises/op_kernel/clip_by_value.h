/*!
 * \file clip_by_value.h
 * \brief ClipByValue 算子 kernel 类定义
 *
 * 数值裁剪算子：y = max(min(x, clip_value_max), clip_value_min)
 * 三条 TQue<VECIN> 队列（x / clip_value_min / clip_value_max）+ 一条 TQue<VECOUT> 队列（y），
 * kernel 内复用 Min/Max 指令连续两次裁剪：
 *   Min（x 与 clip_value_max 取小）→ Max（与 clip_value_min 取大）；
 * 第一级 Min 的结果直接写入 VECOUT 队列的 AllocTensor 输出，
 * 第二级 Max 原位复用输出 Tensor 作为中间结果，全程无需临时 Tensor。
 */

#ifndef CLIPBYVALUE_H
#define CLIPBYVALUE_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "clip_by_value_tiling_data.h"
#include "clip_by_value_tiling_key.h"

namespace NsClipByValue {

using namespace AscendC;

constexpr int32_t BUFFER_NUM = 2;

template <typename T>
class ClipByValue {
public:
    __aicore__ inline ClipByValue(){};

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR clip_value_min, GM_ADDR clip_value_max, GM_ADDR y, const ClipByValueTilingData* tilingData);
    __aicore__ inline void Process();

private:
    __aicore__ inline void CopyIn(int64_t offset, int64_t currentNum);
    __aicore__ inline void CopyOut(int64_t offset, int64_t currentNum);
    __aicore__ inline void Compute(int64_t currentNum);

private:
    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueueX;
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueueMin;
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueueMax;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outputQueueY;

    GlobalTensor<T> inputGMX;
    GlobalTensor<T> clipValueMinGM_;
    GlobalTensor<T> clipValueMaxGM_;
    GlobalTensor<T> outputGMY;

    int64_t blockLength_ = 0;
    int64_t ubLength_ = 0;
};

template <typename T>
__aicore__ inline void ClipByValue<T>::Init(GM_ADDR x, GM_ADDR clip_value_min, GM_ADDR clip_value_max, GM_ADDR y, const ClipByValueTilingData* tilingData)
{
    // 多核数据切分：每核起始地址 = GetBlockIdx() * blockFactor，末核按剩余元素数收敛
    const int64_t start = static_cast<int64_t>(AscendC::GetBlockIdx()) * tilingData->blockFactor;
    const int64_t remaining = tilingData->totalNum - start;
    blockLength_ = remaining > tilingData->blockFactor ? tilingData->blockFactor : (remaining > 0 ? remaining : 0);
    ubLength_ = tilingData->ubFactor > 0 ? tilingData->ubFactor : (blockLength_ > 0 ? blockLength_ : 1);
    // 单块元素数钳制：字节量不超过 DataCopyParams 的 uint16 上限，并控制 UB 占用
    constexpr int64_t MAX_UB_CHUNK = 4096;
    if (ubLength_ > MAX_UB_CHUNK) {
        ubLength_ = MAX_UB_CHUNK;
    }

    // 三路输入与一路输出均按 GetBlockIdx() 设置每核 GM 起始地址
    inputGMX.SetGlobalBuffer((__gm__ T*)x + start, blockLength_);
    clipValueMinGM_.SetGlobalBuffer((__gm__ T*)clip_value_min + start, blockLength_);
    clipValueMaxGM_.SetGlobalBuffer((__gm__ T*)clip_value_max + start, blockLength_);
    outputGMY.SetGlobalBuffer((__gm__ T*)y + start, blockLength_);

    // 为三条 VECIN 队列与一条 VECOUT 队列分配 UB 内存（输出复用为中间结果，无 VECCALC 临时）
    pipe.InitBuffer(inputQueueX, BUFFER_NUM, ubLength_ * sizeof(T));
    pipe.InitBuffer(inputQueueMin, BUFFER_NUM, ubLength_ * sizeof(T));
    pipe.InitBuffer(inputQueueMax, BUFFER_NUM, ubLength_ * sizeof(T));
    pipe.InitBuffer(outputQueueY, BUFFER_NUM, ubLength_ * sizeof(T));
}

template <typename T>
__aicore__ inline void ClipByValue<T>::CopyIn(int64_t offset, int64_t currentNum)
{
    // 三条 VECIN 队列的编排：三次 AllocTensor / DataCopyPad / EnQue
    // offset 为 UB 内的元素偏移（与 GM 视图中每核数据的起始对齐），直接作为 GM 下标使用
    const uint16_t blockLen = static_cast<uint16_t>(currentNum * sizeof(T));
    DataCopyParams copyParams = {1, blockLen, 0, 0};
    DataCopyPadParams padParams = {false, 0, 0, 0};
    LocalTensor<T> xLocal = inputQueueX.AllocTensor<T>();
    LocalTensor<T> minLocal = inputQueueMin.AllocTensor<T>();
    LocalTensor<T> maxLocal = inputQueueMax.AllocTensor<T>();
    DataCopyPad(xLocal, inputGMX[offset], copyParams, padParams);
    DataCopyPad(minLocal, clipValueMinGM_[offset], copyParams, padParams);
    DataCopyPad(maxLocal, clipValueMaxGM_[offset], copyParams, padParams);
    inputQueueX.EnQue(xLocal);
    inputQueueMin.EnQue(minLocal);
    inputQueueMax.EnQue(maxLocal);
}

template <typename T>
__aicore__ inline void ClipByValue<T>::Compute(int64_t currentNum)
{
    const uint32_t count = static_cast<uint32_t>(currentNum);
    // 按序 DeQue 三路输入
    LocalTensor<T> xLocal = inputQueueX.DeQue<T>();
    LocalTensor<T> minLocal = inputQueueMin.DeQue<T>();
    LocalTensor<T> maxLocal = inputQueueMax.DeQue<T>();
    LocalTensor<T> yLocal = outputQueueY.AllocTensor<T>();

    // 两级裁剪：y = max(min(x, clip_value_max), clip_value_min)
    // 第一级 Min 结果直接写入 VECOUT 的 yLocal，第二级 Max 原位复用 yLocal，
    // 输出 Tensor 兼作中间结果，无需任何临时 Tensor
    AscendC::Min(yLocal, xLocal, maxLocal, count); // min(x, clip_value_max)
    AscendC::Max(yLocal, yLocal, minLocal, count); // max(·, clip_value_min)

    outputQueueY.EnQue<T>(yLocal);
    inputQueueX.FreeTensor(xLocal);
    inputQueueMin.FreeTensor(minLocal);
    inputQueueMax.FreeTensor(maxLocal);
}

template <typename T>
__aicore__ inline void ClipByValue<T>::CopyOut(int64_t offset, int64_t currentNum)
{
    // offset 为 UB 内的元素偏移，与 CopyIn 使用同一 GM 下标语义
    const uint16_t blockLen = static_cast<uint16_t>(currentNum * sizeof(T));
    DataCopyParams copyParams = {1, blockLen, 0, 0};
    LocalTensor<T> yLocal = outputQueueY.DeQue<T>();
    DataCopyPad(outputGMY[offset], yLocal, copyParams);
    outputQueueY.FreeTensor(yLocal);
}

template <typename T>
__aicore__ inline void ClipByValue<T>::Process()
{
    // 按 ubLength_ 推进直至覆盖每核全部数据（末块按剩余收敛），保证尾部数据不丢失
    for (int64_t offset = 0; offset < blockLength_; offset += ubLength_) {
        const int64_t remaining = blockLength_ - offset;
        const int64_t currentNum = remaining < ubLength_ ? remaining : ubLength_;
        CopyIn(offset, currentNum);
        Compute(currentNum);
        CopyOut(offset, currentNum);
    }
}

} // namespace NsClipByValue
#endif // CLIPBYVALUE_H
