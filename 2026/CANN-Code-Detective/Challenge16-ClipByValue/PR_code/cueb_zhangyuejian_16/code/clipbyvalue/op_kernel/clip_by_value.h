/*!
 * \file clip_by_value.h
 * \brief ClipByValue kernel：两段流水 + 静态 UB 直排，无 TPipe / 无 TBuf
 *
 * 设计：
 *   每核数据切成两段，两段各占一组缓冲（x / clipMin / clipMax），顺序是：
 *   搬入段0 → 搬入段1 → 算段0 → 搬出段0 → 算段1 → 搬出段1。
 *   MTE2 搬段1 时向量在算段0；MTE3 搬出段0 时 MTE2 已经在搬后面的数据，
 *   三条流水线不互相空等。缓冲按 512B 对齐摆放，避免搬运跨 bank 被拆 burst。
 */

#ifndef CLIPBYVALUE_H
#define CLIPBYVALUE_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "clip_by_value_tiling_data.h"
#include "clip_by_value_tiling_key.h"

namespace NsClipByValue {

using namespace AscendC;

constexpr event_t EV_LOAD_0 = EVENT_ID0;
constexpr event_t EV_LOAD_1 = EVENT_ID1;
constexpr event_t EV_CALC_0 = EVENT_ID2;
constexpr event_t EV_CALC_1 = EVENT_ID3;

template <typename T>
class ClipByValue {
public:
    __aicore__ inline ClipByValue() {}

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR clip_value_min, GM_ADDR clip_value_max, GM_ADDR y,
                                const ClipByValueTilingData* tilingData);
    __aicore__ inline void Process();

private:
    __aicore__ inline LocalTensor<T> XBuf(int64_t stage);
    __aicore__ inline LocalTensor<T> MinBuf(int64_t stage);
    __aicore__ inline LocalTensor<T> MaxBuf(int64_t stage);
    __aicore__ inline void CopyIn(int64_t offset, int64_t currentNum, int64_t stage, event_t ev);
    __aicore__ inline void Compute(int64_t currentNum, int64_t stage, event_t ev);
    __aicore__ inline void CopyOut(int64_t offset, int64_t currentNum, int64_t stage);

private:
    GlobalTensor<T> xGm;
    GlobalTensor<T> minGm;
    GlobalTensor<T> maxGm;
    GlobalTensor<T> yGm;

    int64_t blockLength_ = 0;
    int64_t ubLength_ = 0;
    int64_t regionBytes_ = 0;
};

template <typename T>
__aicore__ inline LocalTensor<T> ClipByValue<T>::XBuf(int64_t stage)
{
    return LocalTensor<T>(TPosition::VECCALC, static_cast<uint32_t>(stage * 3 * regionBytes_),
                          static_cast<uint32_t>(ubLength_));
}

template <typename T>
__aicore__ inline LocalTensor<T> ClipByValue<T>::MinBuf(int64_t stage)
{
    return LocalTensor<T>(TPosition::VECCALC, static_cast<uint32_t>((stage * 3 + 1) * regionBytes_),
                          static_cast<uint32_t>(ubLength_));
}

template <typename T>
__aicore__ inline LocalTensor<T> ClipByValue<T>::MaxBuf(int64_t stage)
{
    return LocalTensor<T>(TPosition::VECCALC, static_cast<uint32_t>((stage * 3 + 2) * regionBytes_),
                          static_cast<uint32_t>(ubLength_));
}

template <typename T>
__aicore__ inline void ClipByValue<T>::Init(GM_ADDR x, GM_ADDR clip_value_min, GM_ADDR clip_value_max, GM_ADDR y,
                                            const ClipByValueTilingData* tilingData)
{
    int64_t blockIdx = static_cast<int64_t>(GetBlockIdx());
    int64_t start = blockIdx * tilingData->blockFactor;
    int64_t remain = tilingData->totalNum - start;
    if (remain < 0) {
        remain = 0;
    }
    blockLength_ = remain < tilingData->blockFactor ? remain : tilingData->blockFactor;
    ubLength_ = tilingData->ubFactor < blockLength_ ? tilingData->ubFactor : blockLength_;

    xGm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x) + start, static_cast<uint32_t>(blockLength_));
    minGm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(clip_value_min) + start, static_cast<uint32_t>(blockLength_));
    maxGm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(clip_value_max) + start, static_cast<uint32_t>(blockLength_));
    yGm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(y) + start, static_cast<uint32_t>(blockLength_));

    // 每区按 512B 对齐摆放：UB 里的 DataCopy 起始地址落在 512B 边界上，
    // 搬运不会因为跨 bank 边界被拆成额外 burst。
    constexpr int64_t ALIGN_BYTES = 512;
    regionBytes_ = (ubLength_ * static_cast<int64_t>(sizeof(T)) + ALIGN_BYTES - 1) / ALIGN_BYTES * ALIGN_BYTES;
}

template <typename T>
__aicore__ inline void ClipByValue<T>::CopyIn(int64_t offset, int64_t currentNum, int64_t stage, event_t ev)
{
    LocalTensor<T> xLocal = XBuf(stage);
    LocalTensor<T> minLocal = MinBuf(stage);
    LocalTensor<T> maxLocal = MaxBuf(stage);

    int64_t bytes = currentNum * static_cast<int64_t>(sizeof(T));
    if ((bytes % 32) == 0) {
        DataCopy(xLocal, xGm[offset], static_cast<uint32_t>(currentNum));
        DataCopy(minLocal, minGm[offset], static_cast<uint32_t>(currentNum));
        DataCopy(maxLocal, maxGm[offset], static_cast<uint32_t>(currentNum));
    } else {
        DataCopyExtParams params{1U, static_cast<uint32_t>(bytes), 0U, 0U, 0U};
        DataCopyPadExtParams<T> padParams{false, 0U, 0U, 0U};
        DataCopyPad(xLocal, xGm[offset], params, padParams);
        DataCopyPad(minLocal, minGm[offset], params, padParams);
        DataCopyPad(maxLocal, maxGm[offset], params, padParams);
    }
    SetFlag<HardEvent::MTE2_V>(ev);
}

template <typename T>
__aicore__ inline void ClipByValue<T>::Compute(int64_t currentNum, int64_t stage, event_t ev)
{
    LocalTensor<T> xLocal = XBuf(stage);
    LocalTensor<T> minLocal = MinBuf(stage);
    LocalTensor<T> maxLocal = MaxBuf(stage);

    // 向量指令按 8 元素向上取整，多算的 lane 留在缓冲内，不参与搬出
    int64_t vcount = (currentNum + 7) / 8 * 8;
    if (vcount > ubLength_) {
        vcount = ubLength_;
    }
    Min(xLocal, xLocal, maxLocal, static_cast<int32_t>(vcount));
    Max(xLocal, xLocal, minLocal, static_cast<int32_t>(vcount));
    SetFlag<HardEvent::V_MTE3>(ev);
}

template <typename T>
__aicore__ inline void ClipByValue<T>::CopyOut(int64_t offset, int64_t currentNum, int64_t stage)
{
    LocalTensor<T> xLocal = XBuf(stage);
    int64_t bytes = currentNum * static_cast<int64_t>(sizeof(T));
    if ((bytes % 32) == 0) {
        DataCopy(yGm[offset], xLocal, static_cast<uint32_t>(currentNum));
    } else {
        DataCopyExtParams params{1U, static_cast<uint32_t>(bytes), 0U, 0U, 0U};
        DataCopyPad(yGm[offset], xLocal, params);
    }
}

template <typename T>
__aicore__ inline void ClipByValue<T>::Process()
{
    if (blockLength_ <= 0 || ubLength_ <= 0) {
        return;
    }

    // 两段流水：搬段1 与算段0 重叠，搬出段0 与搬段1、算段1 重叠
    if (blockLength_ == 2 * ubLength_) {
        CopyIn(0, ubLength_, 0, EV_LOAD_0);
        CopyIn(ubLength_, ubLength_, 1, EV_LOAD_1);

        WaitFlag<HardEvent::MTE2_V>(EV_LOAD_0);
        Compute(ubLength_, 0, EV_CALC_0);
        WaitFlag<HardEvent::V_MTE3>(EV_CALC_0);
        CopyOut(0, ubLength_, 0);

        WaitFlag<HardEvent::MTE2_V>(EV_LOAD_1);
        Compute(ubLength_, 1, EV_CALC_1);
        WaitFlag<HardEvent::V_MTE3>(EV_CALC_1);
        CopyOut(ubLength_, ubLength_, 1);
        return;
    }

    if (blockLength_ <= ubLength_) {
        CopyIn(0, blockLength_, 0, EV_LOAD_0);
        WaitFlag<HardEvent::MTE2_V>(EV_LOAD_0);
        Compute(blockLength_, 0, EV_CALC_0);
        WaitFlag<HardEvent::V_MTE3>(EV_CALC_0);
        CopyOut(0, blockLength_, 0);
        return;
    }

    for (int64_t offset = 0; offset < blockLength_; offset += ubLength_) {
        int64_t currentNum = blockLength_ - offset;
        if (currentNum > ubLength_) {
            currentNum = ubLength_;
        }
        CopyIn(offset, currentNum, 0, EV_LOAD_0);
        WaitFlag<HardEvent::MTE2_V>(EV_LOAD_0);
        Compute(currentNum, 0, EV_CALC_0);
        WaitFlag<HardEvent::V_MTE3>(EV_CALC_0);
        CopyOut(offset, currentNum, 0);
    }
}

} // namespace NsClipByValue
#endif // CLIPBYVALUE_H
