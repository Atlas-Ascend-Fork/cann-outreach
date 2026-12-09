/*!
 * \file clip_by_value.h
 * \brief ClipByValue 算子 kernel 类定义
 *
 * 计算语义：
 *
 *     y[i] = max(min(x[i], clip_value_max[i]), clip_value_min[i])
 *
 * ★ 三输入编排（与 C14 同构）：
 *   三条 VECIN 队列（inputQueueX / inputQueueMin / inputQueueMax）各自 InitBuffer，
 *   CopyIn 中三次 AllocTensor → DataCopy → EnQue；Compute 中按序 DeQue、算完统一 FreeTensor；
 *   四条 GlobalTensor 都按 GetBlockIdx() 设置每核 GM 起始地址（多核切分口径与输入完全一致）。
 *
 * ★ 裁剪逻辑（与 C13 的 Min/Max 复用）：
 *   先 min(x, max) 上界裁剪，再 max(result, min) 下界裁剪，
 *   输出 Tensor 复用作中间结果，无需 TBuf 与属性。
 *
 * ★ 无属性：与 C13 的 LeakyRelu（有 negativeSlope）不同，本题 tiling 结构体
 *   仅含 totalNum/blockFactor/ubFactor，无属性字段。
 */

#ifndef CLIPBYVALUE_H
#define CLIPBYVALUE_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "clip_by_value_tiling_data.h"
#include "clip_by_value_tiling_key.h"

namespace NsClipByValue {

using namespace AscendC;

constexpr int32_t BUFFER_NUM = 2; // 每队列 buffer 块数（双缓冲）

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

private:
    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueueX;
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueueMin;
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueueMax;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outputQueueY;

    GlobalTensor<T> inputGMX;
    GlobalTensor<T> inputGMMin;
    GlobalTensor<T> inputGMMax;
    GlobalTensor<T> outputGMY;

    int64_t blockLength_ = 0; // 本核负责的元素总数
    int64_t ubLength_ = 0;    // 单个 tile 的元素个数
    int64_t tileNum_ = 0;     // 本核需要的 tile 数量

    // ★ 标量单元 ↔ DMA 流水之间的两条显式同步事件（详见 C14 文件头注释）：
    int32_t eventMte2S_ = 0;
    int32_t eventSMte3_ = 0;
};

template <typename T>
__aicore__ inline void ClipByValue<T>::Init(GM_ADDR x, GM_ADDR clip_value_min, GM_ADDR clip_value_max, GM_ADDR y,
                                            const ClipByValueTilingData* tilingData)
{
    const int64_t totalNum = tilingData->totalNum;
    const int64_t blockOffset = static_cast<int64_t>(GetBlockIdx()) * tilingData->blockFactor;

    blockLength_ = tilingData->blockFactor;
    if (blockOffset + blockLength_ > totalNum) {
        blockLength_ = totalNum - blockOffset;
    }
    if (blockLength_ <= 0) {
        blockLength_ = 0;
        ubLength_ = 0;
        tileNum_ = 0;
        return;
    }

    ubLength_ = tilingData->ubFactor;
    if (ubLength_ > blockLength_) {
        ubLength_ = blockLength_;
    }
    if (ubLength_ <= 0) {
        tileNum_ = 0;
        return;
    }
    tileNum_ = (blockLength_ + ubLength_ - 1) / ubLength_;

    // 三输入 + 一输出，四者的 GM 切分口径完全一致
    inputGMX.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x) + blockOffset, blockLength_);
    inputGMMin.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(clip_value_min) + blockOffset, blockLength_);
    inputGMMax.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(clip_value_max) + blockOffset, blockLength_);
    outputGMY.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(y) + blockOffset, blockLength_);

    // ★ UB 申请量：4 个队列 × BUFFER_NUM 个 buffer × ubFactor × sizeof(T)
    const int64_t bufferElems = tilingData->ubFactor > 0 ? tilingData->ubFactor : 1;
    pipe.InitBuffer(inputQueueX, BUFFER_NUM, static_cast<uint32_t>(bufferElems * sizeof(T)));
    pipe.InitBuffer(inputQueueMin, BUFFER_NUM, static_cast<uint32_t>(bufferElems * sizeof(T)));
    pipe.InitBuffer(inputQueueMax, BUFFER_NUM, static_cast<uint32_t>(bufferElems * sizeof(T)));
    pipe.InitBuffer(outputQueueY, BUFFER_NUM, static_cast<uint32_t>(bufferElems * sizeof(T)));

    eventMte2S_ = static_cast<int32_t>(pipe.AllocEventID<HardEvent::MTE2_S>());
    eventSMte3_ = static_cast<int32_t>(pipe.AllocEventID<HardEvent::S_MTE3>());
}

template <typename T>
__aicore__ inline void ClipByValue<T>::Process()
{
    if (blockLength_ <= 0 || tileNum_ <= 0) {
        return;
    }
    for (int64_t i = 0; i < tileNum_; i++) {
        int64_t currentNum = blockLength_ - i * ubLength_;
        if (currentNum > ubLength_) {
            currentNum = ubLength_;
        }
        if (currentNum <= 0) {
            break;
        }
        CopyIn(i, currentNum);
        Compute(currentNum);
        CopyOut(i, currentNum);
    }

    pipe.ReleaseEventID<HardEvent::MTE2_S>(eventMte2S_);
    pipe.ReleaseEventID<HardEvent::S_MTE3>(eventSMte3_);
}

template <typename T>
__aicore__ inline void ClipByValue<T>::CopyIn(int64_t progress, int64_t currentNum)
{
    LocalTensor<T> xLocal = inputQueueX.AllocTensor<T>();
    LocalTensor<T> minLocal = inputQueueMin.AllocTensor<T>();
    LocalTensor<T> maxLocal = inputQueueMax.AllocTensor<T>();
    const int64_t offset = progress * ubLength_;

    constexpr int64_t alignNum = 32 / sizeof(T);
    if (currentNum % alignNum == 0) {
        DataCopy(xLocal, inputGMX[offset], static_cast<uint32_t>(currentNum));
        DataCopy(minLocal, inputGMMin[offset], static_cast<uint32_t>(currentNum));
        DataCopy(maxLocal, inputGMMax[offset], static_cast<uint32_t>(currentNum));
    } else {
        const DataCopyExtParams copyParams{
            1, static_cast<uint32_t>(currentNum * sizeof(T)), 0, 0, 0};
        const uint8_t padElems = static_cast<uint8_t>(alignNum - currentNum % alignNum);
        const DataCopyPadExtParams<T> padParams{true, 0, padElems, static_cast<T>(0)};
        DataCopyPad(xLocal, inputGMX[offset], copyParams, padParams);
        DataCopyPad(minLocal, inputGMMin[offset], copyParams, padParams);
        DataCopyPad(maxLocal, inputGMMax[offset], copyParams, padParams);
    }
    SetFlag<HardEvent::MTE2_S>(eventMte2S_);
    WaitFlag<HardEvent::MTE2_S>(eventMte2S_);
    inputQueueX.EnQue(xLocal);
    inputQueueMin.EnQue(minLocal);
    inputQueueMax.EnQue(maxLocal);
}

template <typename T>
__aicore__ inline void ClipByValue<T>::Compute(int64_t currentNum)
{
    LocalTensor<T> xLocal = inputQueueX.DeQue<T>();
    LocalTensor<T> minLocal = inputQueueMin.DeQue<T>();
    LocalTensor<T> maxLocal = inputQueueMax.DeQue<T>();
    LocalTensor<T> yLocal = outputQueueY.AllocTensor<T>();
    const int32_t count = static_cast<int32_t>(currentNum);

    // ★ y = max(min(x, max), min)
    //   fp16 路径：half → float 的显式转换，三步运算在 fp32 中间结果上完成
    for (int32_t i = 0; i < count; i++) {
        const float vX = static_cast<float>(xLocal.GetValue(i));
        const float vMin = static_cast<float>(minLocal.GetValue(i));
        const float vMax = static_cast<float>(maxLocal.GetValue(i));
        float r = vX;
        if (r > vMax) r = vMax;  // min(x, max) — 上界裁剪
        if (r < vMin) r = vMin;  // max(result, min) — 下界裁剪
        yLocal.SetValue(i, static_cast<T>(r));
    }

    SetFlag<HardEvent::S_MTE3>(eventSMte3_);
    WaitFlag<HardEvent::S_MTE3>(eventSMte3_);

    outputQueueY.EnQue(yLocal);
    inputQueueX.FreeTensor(xLocal);
    inputQueueMin.FreeTensor(minLocal);
    inputQueueMax.FreeTensor(maxLocal);
}

template <typename T>
__aicore__ inline void ClipByValue<T>::CopyOut(int64_t progress, int64_t currentNum)
{
    LocalTensor<T> yLocal = outputQueueY.DeQue<T>();
    const int64_t offset = progress * ubLength_;

    constexpr int64_t alignNum = 32 / sizeof(T);
    if (currentNum % alignNum == 0) {
        DataCopy(outputGMY[offset], yLocal, static_cast<uint32_t>(currentNum));
    } else {
        const DataCopyExtParams copyParams{
            1, static_cast<uint32_t>(currentNum * sizeof(T)), 0, 0, 0};
        DataCopyPad(outputGMY[offset], yLocal, copyParams);
    }
    outputQueueY.FreeTensor(yLocal);
}

} // namespace NsClipByValue
#endif // CLIPBYVALUE_H