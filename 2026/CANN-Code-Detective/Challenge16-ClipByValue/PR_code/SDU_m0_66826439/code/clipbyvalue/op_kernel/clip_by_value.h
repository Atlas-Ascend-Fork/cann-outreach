/*!
 * \file clip_by_value.h
 * \brief ClipByValue 算子 kernel 类定义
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
    __aicore__ inline void CopyIn(int64_t progress, int64_t currentNum);
    __aicore__ inline void CopyOut(int64_t progress, int64_t currentNum);
    __aicore__ inline void Compute(int64_t currentNum);
    // GM -> UB / UB -> GM 统一按有效字节搬运（DataCopyPad）：整块与尾块走同一路径，尾块不会越界
    __aicore__ inline void CopyGmToUb(const LocalTensor<T>& dst, const GlobalTensor<T>& src, int64_t offset, int64_t currentNum);
    __aicore__ inline void CopyUbToGm(const GlobalTensor<T>& dst, const LocalTensor<T>& src, int64_t offset, int64_t currentNum);

private:
    TPipe pipe;
    // 三条 VECIN 队列分别承载 x / clip_value_min / clip_value_max，一条 VECOUT 队列承载 y，均为 BUFFER_NUM=2 双缓冲
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueueX;
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueueClipMin;
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueueClipMax;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outputQueueY;

    GlobalTensor<T> inputGMX;
    GlobalTensor<T> inputGMClipMin;
    GlobalTensor<T> inputGMClipMax;
    GlobalTensor<T> outputGMY;

    int64_t gmOffset_ = 0;     // 本核负责区域在 GM 中的起始偏移（元素个数）
    int64_t blockLength_ = 0;  // 本核实际处理的元素个数（末核不足 blockFactor 时在此钳位）
    int64_t ubLength_ = 0;     // 单个 tile 最多处理的元素个数
};

// 多核切分：第 blockIdx 个核负责 [blockIdx * blockFactor, blockIdx * blockFactor + blockLength_)。
// blockFactor 由 host 侧按 256 元素对齐后下发，因此每个核的 GM 起始地址天然 32B 对齐。
template <typename T>
__aicore__ inline void ClipByValue<T>::Init(GM_ADDR x, GM_ADDR clip_value_min, GM_ADDR clip_value_max, GM_ADDR y, const ClipByValueTilingData* tilingData)
{
    const int64_t blockIdx = static_cast<int64_t>(GetBlockIdx());
    gmOffset_ = blockIdx * tilingData->blockFactor;
    // 末核只处理剩余部分，避免越界访问 GM
    blockLength_ = tilingData->totalNum - gmOffset_;
    if (blockLength_ > tilingData->blockFactor) {
        blockLength_ = tilingData->blockFactor;
    }
    if (blockLength_ < 0) {
        blockLength_ = 0;
    }
    ubLength_ = tilingData->ubFactor;

    // 四条队列均按 ubFactor 个元素分配；ubFactor 已由 host 侧对齐到 256 的倍数，满足 InitBuffer 的 32B 对齐要求
    const uint32_t bufferSize = static_cast<uint32_t>(ubLength_ * static_cast<int64_t>(sizeof(T)));
    pipe.InitBuffer(inputQueueX, BUFFER_NUM, bufferSize);
    pipe.InitBuffer(inputQueueClipMin, BUFFER_NUM, bufferSize);
    pipe.InitBuffer(inputQueueClipMax, BUFFER_NUM, bufferSize);
    pipe.InitBuffer(outputQueueY, BUFFER_NUM, bufferSize);

    // GM_ADDR 为 __gm__ uint8_t*，需显式转换为元素类型指针
    inputGMX.SetGlobalBuffer((__gm__ T*)x);
    inputGMClipMin.SetGlobalBuffer((__gm__ T*)clip_value_min);
    inputGMClipMax.SetGlobalBuffer((__gm__ T*)clip_value_max);
    outputGMY.SetGlobalBuffer((__gm__ T*)y);
}

template <typename T>
__aicore__ inline void ClipByValue<T>::CopyGmToUb(const LocalTensor<T>& dst, const GlobalTensor<T>& src, int64_t offset, int64_t currentNum)
{
    // 连续搬运（blockCount=1），blockLen 为有效字节数；尾块不足 32B 的部分不读、不写
    DataCopyExtParams copyParams{1, static_cast<uint32_t>(currentNum * static_cast<int64_t>(sizeof(T))), 0, 0, 0};
    DataCopyPadExtParams<T> padParams{false, 0, 0, 0};
    DataCopyPad(dst, src[offset], copyParams, padParams);
}

template <typename T>
__aicore__ inline void ClipByValue<T>::CopyUbToGm(const GlobalTensor<T>& dst, const LocalTensor<T>& src, int64_t offset, int64_t currentNum)
{
    DataCopyExtParams copyParams{1, static_cast<uint32_t>(currentNum * static_cast<int64_t>(sizeof(T))), 0, 0, 0};
    DataCopyPad(dst[offset], src, copyParams);
}

template <typename T>
__aicore__ inline void ClipByValue<T>::CopyIn(int64_t progress, int64_t currentNum)
{
    const int64_t offset = gmOffset_ + progress;
    LocalTensor<T> xLocal = inputQueueX.AllocTensor<T>();
    LocalTensor<T> clipMinLocal = inputQueueClipMin.AllocTensor<T>();
    LocalTensor<T> clipMaxLocal = inputQueueClipMax.AllocTensor<T>();

    CopyGmToUb(xLocal, inputGMX, offset, currentNum);
    CopyGmToUb(clipMinLocal, inputGMClipMin, offset, currentNum);
    CopyGmToUb(clipMaxLocal, inputGMClipMax, offset, currentNum);

    inputQueueX.EnQue(xLocal);
    inputQueueClipMin.EnQue(clipMinLocal);
    inputQueueClipMax.EnQue(clipMaxLocal);
}

template <typename T>
__aicore__ inline void ClipByValue<T>::Compute(int64_t currentNum)
{
    LocalTensor<T> xLocal = inputQueueX.DeQue<T>();
    LocalTensor<T> clipMinLocal = inputQueueClipMin.DeQue<T>();
    LocalTensor<T> clipMaxLocal = inputQueueClipMax.DeQue<T>();
    LocalTensor<T> yLocal = outputQueueY.AllocTensor<T>();

    const int32_t calCount = static_cast<int32_t>(currentNum);
    // 先裁上界：tmp = min(x, clip_value_max)
    Min(yLocal, xLocal, clipMaxLocal, calCount);
    // 再裁下界：y = max(tmp, clip_value_min)，输出 Tensor 直接复用为中间结果，无需额外 TBuf
    Max(yLocal, yLocal, clipMinLocal, calCount);

    outputQueueY.EnQue(yLocal);
    inputQueueX.FreeTensor(xLocal);
    inputQueueClipMin.FreeTensor(clipMinLocal);
    inputQueueClipMax.FreeTensor(clipMaxLocal);
}

template <typename T>
__aicore__ inline void ClipByValue<T>::CopyOut(int64_t progress, int64_t currentNum)
{
    LocalTensor<T> yLocal = outputQueueY.DeQue<T>();
    CopyUbToGm(outputGMY, yLocal, gmOffset_ + progress, currentNum);
    outputQueueY.FreeTensor(yLocal);
}

template <typename T>
__aicore__ inline void ClipByValue<T>::Process()
{
    if (blockLength_ <= 0 || ubLength_ <= 0) {
        return;
    }
    const int64_t tileNum = (blockLength_ + ubLength_ - 1) / ubLength_;
    for (int64_t i = 0; i < tileNum; ++i) {
        const int64_t progress = i * ubLength_;
        int64_t currentNum = blockLength_ - progress;
        if (currentNum > ubLength_) {
            currentNum = ubLength_;
        }
        CopyIn(progress, currentNum);
        Compute(currentNum);
        CopyOut(progress, currentNum);
    }
}

} // namespace NsClipByValue
#endif // CLIPBYVALUE_H
