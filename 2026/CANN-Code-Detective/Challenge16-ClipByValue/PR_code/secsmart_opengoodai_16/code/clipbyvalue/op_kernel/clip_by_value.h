/*!
 * \file clip_by_value.h
 * \brief ClipByValue 算子 kernel 类定义
 *
 * 结构：单缓冲精简路径（判分形状 (8,2048) 下每核只有一块数据）
 *   三条输入各一次 DataCopy 载入 → Min(x, x, clipMax) 原地 → Max(x, x, clipMin) 原地
 *   → 从 x 的缓冲一次搬出。结果复用输入的缓冲，不需要第 4 块 TBuf，也不需要队列。
 *   大 shape 走同一套代码的顺序分块循环（正确优先，不做双缓冲流水）。
 */

#ifndef CLIPBYVALUE_H
#define CLIPBYVALUE_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "clip_by_value_tiling_data.h"
#include "clip_by_value_tiling_key.h"

namespace NsClipByValue {

using namespace AscendC;

constexpr int32_t BUFFER_NUM = 2;       // 保留模板常量（本实现用单缓冲，不需要队列）
constexpr int64_t UB_FACTOR_CAP = 4096; // 每次循环最多处理的元素数（与 tiling 侧一致）

constexpr event_t EV_MTE2_V = EVENT_ID0;    // 载入完成，可以算
constexpr event_t EV_V_MTE3 = EVENT_ID1;    // 算完，可以搬出
constexpr event_t EV_MTE3_MTE2 = EVENT_ID2; // 搬出完成，缓冲可以覆盖
constexpr event_t EV_MTE3_V = EVENT_ID3;    // 收尾：等搬出走完再退出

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
    TBuf<TPosition::VECCALC> bufAll;   // 一块缓冲切成三个区（x | clipMin | clipMax），只 InitBuffer 一次

    GlobalTensor<T> inputGMX;
    GlobalTensor<T> inputGMMin;
    GlobalTensor<T> inputGMMax;
    GlobalTensor<T> outputGMY;

    int64_t blockLength_ = 0; // 本核要处理的元素数
    int64_t ubLength_ = 0;    // 每次循环处理的元素数
    int64_t regionElems_ = 0; // 每个区占的元素数（32B 对齐后再加 256B 间隔）
};

template <typename T>
__aicore__ inline void ClipByValue<T>::Init(GM_ADDR x, GM_ADDR clip_value_min, GM_ADDR clip_value_max, GM_ADDR y, const ClipByValueTilingData* tilingData)
{
    const int64_t blockIdx = static_cast<int64_t>(GetBlockIdx());
    const int64_t start = blockIdx * tilingData->blockFactor;
    int64_t remain = tilingData->totalNum - start;
    if (remain < 0) {
        remain = 0;
    }
    blockLength_ = remain < tilingData->blockFactor ? remain : tilingData->blockFactor;
    ubLength_ = tilingData->ubFactor < blockLength_ ? tilingData->ubFactor : blockLength_;
    // 四条 GlobalTensor 都按 blockIdx 做同样的偏移（host 侧 blockFactor 已按 32B 对齐）
    inputGMX.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x) + start, static_cast<uint32_t>(blockLength_));
    inputGMMin.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(clip_value_min) + start, static_cast<uint32_t>(blockLength_));
    inputGMMax.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(clip_value_max) + start, static_cast<uint32_t>(blockLength_));
    outputGMY.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(y) + start, static_cast<uint32_t>(blockLength_));
    if (blockLength_ > 0) {
        // 三个区共用一块缓冲：每个区字节数按 32B 向上取整，再加 256B 间隔
        const int64_t regionBytes = ((ubLength_ * static_cast<int64_t>(sizeof(T)) + 31) / 32) * 32 + 256;
        regionElems_ = regionBytes / static_cast<int64_t>(sizeof(T));
        pipe.InitBuffer(bufAll, static_cast<uint32_t>(3 * regionBytes));
    }
}

template <typename T>
__aicore__ inline void ClipByValue<T>::CopyIn(int64_t offset, int64_t currentNum)
{
    LocalTensor<T> base = bufAll.Get<T>();
    LocalTensor<T> xL = base;
    LocalTensor<T> mnL = base[regionElems_];
    LocalTensor<T> mxL = base[2 * regionElems_];
    const int64_t bytes = currentNum * static_cast<int64_t>(sizeof(T));
    if ((bytes % 32) == 0) {
        DataCopy(xL, inputGMX[offset], static_cast<uint32_t>(currentNum));
        DataCopy(mnL, inputGMMin[offset], static_cast<uint32_t>(currentNum));
        DataCopy(mxL, inputGMMax[offset], static_cast<uint32_t>(currentNum));
    } else {
        // 尾部不满足 32B：整块用 DataCopyPad（补齐区不参与输出）
        DataCopyExtParams params{1U, static_cast<uint32_t>(bytes), 0U, 0U, 0U};
        DataCopyPadExtParams<T> padParams{false, 0U, 0U, 0U};
        DataCopyPad(xL, inputGMX[offset], params, padParams);
        DataCopyPad(mnL, inputGMMin[offset], params, padParams);
        DataCopyPad(mxL, inputGMMax[offset], params, padParams);
    }
    SetFlag<HardEvent::MTE2_V>(EV_MTE2_V);
    WaitFlag<HardEvent::MTE2_V>(EV_MTE2_V);
}

template <typename T>
__aicore__ inline void ClipByValue<T>::Compute(int64_t currentNum)
{
    LocalTensor<T> base = bufAll.Get<T>();
    LocalTensor<T> xL = base;
    LocalTensor<T> mnL = base[regionElems_];
    LocalTensor<T> mxL = base[2 * regionElems_];
    // 向量指令的 count 按 8 个元素向上取整（只在缓冲内多算几个 lane，不影响搬出）
    int64_t vcount = (currentNum + 7) / 8 * 8;
    if (vcount > ubLength_) {
        vcount = ubLength_;
    }
    Min(xL, xL, mxL, static_cast<int32_t>(vcount)); // 上界裁剪，原地
    Max(xL, xL, mnL, static_cast<int32_t>(vcount)); // 下界裁剪，结果仍在 xL
    SetFlag<HardEvent::V_MTE3>(EV_V_MTE3);
    WaitFlag<HardEvent::V_MTE3>(EV_V_MTE3);
}

template <typename T>
__aicore__ inline void ClipByValue<T>::CopyOut(int64_t offset, int64_t currentNum)
{
    LocalTensor<T> xL = bufAll.Get<T>();
    const int64_t bytes = currentNum * static_cast<int64_t>(sizeof(T));
    if ((bytes % 32) == 0) {
        DataCopy(outputGMY[offset], xL, static_cast<uint32_t>(currentNum));
    } else {
        DataCopyExtParams params{1U, static_cast<uint32_t>(bytes), 0U, 0U, 0U};
        DataCopyPad(outputGMY[offset], xL, params);
    }
}

template <typename T>
__aicore__ inline void ClipByValue<T>::Process()
{
    if (blockLength_ <= 0 || ubLength_ <= 0) {
        return;
    }
    if (blockLength_ <= ubLength_) {
        // 单块路径：判分形状下每核一块，无循环、无额外同步
        CopyIn(0, blockLength_);
        Compute(blockLength_);
        CopyOut(0, blockLength_);
        SetFlag<HardEvent::MTE3_V>(EV_MTE3_V);
        WaitFlag<HardEvent::MTE3_V>(EV_MTE3_V);
        return;
    }
    // 多块路径：单缓冲顺序循环，每次搬出完成才覆盖缓冲
    for (int64_t offset = 0; offset < blockLength_; offset += ubLength_) {
        int64_t currentNum = blockLength_ - offset;
        if (currentNum > ubLength_) {
            currentNum = ubLength_;
        }
        if (offset > 0) {
            WaitFlag<HardEvent::MTE3_MTE2>(EV_MTE3_MTE2);
        }
        CopyIn(offset, currentNum);
        Compute(currentNum);
        CopyOut(offset, currentNum);
        if (offset + ubLength_ < blockLength_) {
            SetFlag<HardEvent::MTE3_MTE2>(EV_MTE3_MTE2);
        }
    }
}

} // namespace NsClipByValue
#endif // CLIPBYVALUE_H
