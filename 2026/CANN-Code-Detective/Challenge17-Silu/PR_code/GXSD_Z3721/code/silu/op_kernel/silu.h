/*!
 * \file silu.h
 * \brief Silu 算子 kernel 类定义（静态 UB 排布 + 硬事件 + 对齐 DataCopy）
 *
 * 语义：y = x * sigmoid(x) = x / (1 + exp(-x))
 * 说明：
 *   - 不使用 TPipe / TQue：所有缓冲在 UB 中静态排布，同步只用硬事件；
 *   - fp32 直接 Sigmoid+Mul；fp16 先 Cast 到 fp32 计算，再一次 CAST_RINT 舍回 half；
 *   - 对齐 tile 走 DataCopy 单 burst；仅 32B 非整倍的尾块退回 DataCopyPad。
 */

#ifndef SILU_H
#define SILU_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "silu_tiling_data.h"
#include "silu_tiling_key.h"

namespace NsSilu {

using namespace AscendC;

constexpr int64_t UB_ALIGN_BYTES = 32;
constexpr int64_t UB_SIZE_BYTES = 192 * 1024;
constexpr int64_t UB_RESERVED_BYTES = 4096;
// 每元素 UB 预算：x + y + 3 份 fp32 scratch
constexpr int64_t UB_BYTES_PER_ELEM_FP32 = 4 + 4 + 12 + 1;
constexpr int64_t UB_BYTES_PER_ELEM_FP16 = 2 + 2 + 12 + 1;

constexpr event_t EV_MTE2_V = EVENT_ID0;
constexpr event_t EV_V_MTE3 = EVENT_ID1;
constexpr event_t EV_MTE3_V = EVENT_ID2;
constexpr event_t EV_V_MTE2 = EVENT_ID3;   // 向量已读完输入缓冲，可被下一 tile 覆盖

template <typename T>
__aicore__ inline constexpr int64_t ElemPerBlock()
{
    return UB_ALIGN_BYTES / static_cast<int64_t>(sizeof(T));
}

template <typename T>
__aicore__ inline constexpr int64_t UbBytesPerElem()
{
    return (sizeof(T) == 2) ? UB_BYTES_PER_ELEM_FP16 : UB_BYTES_PER_ELEM_FP32;
}

template <typename T>
class Silu {
public:
    __aicore__ inline Silu(){};

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, const __gm__ SiluTilingData* tilingData,
                                int64_t totalNum);
    __aicore__ inline void Process();

private:
    __aicore__ inline void CopyIn(const LocalTensor<T>& dst, int64_t offset, int64_t count);
    __aicore__ inline void CopyOut(const LocalTensor<T>& src, int64_t offset, int64_t count);

private:
    GlobalTensor<T> xGm_;
    GlobalTensor<T> yGm_;
    const __gm__ SiluTilingData* tilingData_ = nullptr;
    int64_t blockLength_ = 0;
};

template <typename T>
__aicore__ inline void Silu<T>::Init(GM_ADDR x, GM_ADDR y, const __gm__ SiluTilingData* tilingData,
                                     int64_t totalNum)
{
    tilingData_ = tilingData;
    const int64_t start = static_cast<int64_t>(GetBlockIdx()) * tilingData->blockFactor;
    const int64_t remain = totalNum - start;
    blockLength_ = (remain < 0) ? 0 : ((remain > tilingData->blockFactor) ? tilingData->blockFactor : remain);

    __gm__ T* xBase = reinterpret_cast<__gm__ T*>(x) + start;
    __gm__ T* yBase = reinterpret_cast<__gm__ T*>(y) + start;
    xGm_.SetGlobalBuffer(xBase, blockLength_);
    yGm_.SetGlobalBuffer(yBase, blockLength_);
}

template <typename T>
__aicore__ inline void Silu<T>::CopyIn(const LocalTensor<T>& dst, int64_t offset, int64_t count)
{
    const int64_t elemPerBlock = ElemPerBlock<T>();
    const int64_t alignCount = ((count + elemPerBlock - 1) / elemPerBlock) * elemPerBlock;
    if (alignCount == count) {
        const int64_t totalBlocks = alignCount / elemPerBlock;
        const DataCopyParams copyParams(static_cast<uint16_t>(1), static_cast<uint16_t>(totalBlocks), 0, 0);
        DataCopy(dst, xGm_[offset], copyParams);
    } else {
        const DataCopyExtParams copyParams(1, static_cast<uint32_t>(count * static_cast<int64_t>(sizeof(T))), 0, 0, 0);
        const DataCopyPadExtParams<T> padParams(true, 0, static_cast<uint8_t>(alignCount - count), static_cast<T>(0));
        DataCopyPad(dst, xGm_[offset], copyParams, padParams);
    }
}

template <typename T>
__aicore__ inline void Silu<T>::CopyOut(const LocalTensor<T>& src, int64_t offset, int64_t count)
{
    const int64_t elemPerBlock = ElemPerBlock<T>();
    const int64_t alignCount = ((count + elemPerBlock - 1) / elemPerBlock) * elemPerBlock;
    if (alignCount == count) {
        const int64_t totalBlocks = alignCount / elemPerBlock;
        const DataCopyParams copyParams(static_cast<uint16_t>(1), static_cast<uint16_t>(totalBlocks), 0, 0);
        DataCopy(yGm_[offset], src, copyParams);
    } else {
        const DataCopyExtParams copyParams(1, static_cast<uint32_t>(count * static_cast<int64_t>(sizeof(T))), 0, 0, 0);
        DataCopyPad(yGm_[offset], src, copyParams);
    }
}

template <typename T>
__aicore__ inline void Silu<T>::Process()
{
    if (blockLength_ <= 0) {
        return;
    }

    const int64_t elemPerBlock = ElemPerBlock<T>();
    int64_t tileElems = (UB_SIZE_BYTES - UB_RESERVED_BYTES) / UbBytesPerElem<T>();
    const int64_t ubFactor = tilingData_->ubFactor;
    if (ubFactor > 0 && ubFactor < tileElems) {
        tileElems = ubFactor;
    }
    if (tileElems < elemPerBlock) {
        tileElems = elemPerBlock;
    }
    tileElems = (tileElems / elemPerBlock) * elemPerBlock;
    // 不要再用 blockLength_ 钳制 tileElems：这会破坏 32B 对齐并导致 UB 地址错位。
    // 尾块长度由循环内的 count=min(blockLength_-offset, tileElems) 单独处理。

    const int64_t tileNum = (blockLength_ + tileElems - 1) / tileElems;
    const int64_t tileBytes = tileElems * static_cast<int64_t>(sizeof(T));
    const int64_t fBytes = 4 * tileElems;

    const LocalTensor<T> xLocal(TPosition::VECIN, 0, static_cast<uint32_t>(tileElems));
    const LocalTensor<T> yLocal(TPosition::VECOUT, static_cast<uint32_t>(tileBytes), static_cast<uint32_t>(tileElems));
    const LocalTensor<float> xf(TPosition::VECCALC, static_cast<uint32_t>(2 * tileBytes), static_cast<uint32_t>(tileElems));
    const LocalTensor<float> sf(TPosition::VECCALC, static_cast<uint32_t>(2 * tileBytes + fBytes), static_cast<uint32_t>(tileElems));
    const LocalTensor<float> yf(TPosition::VECCALC, static_cast<uint32_t>(2 * tileBytes + 2 * fBytes), static_cast<uint32_t>(tileElems));

    CopyIn(xLocal, 0, (blockLength_ < tileElems) ? blockLength_ : tileElems);

    for (int64_t i = 0; i < tileNum; ++i) {
        const int64_t offset = i * tileElems;
        int64_t count = blockLength_ - offset;
        if (count > tileElems) {
            count = tileElems;
        }

        if (i > 0) {
            WaitFlag<HardEvent::MTE3_V>(EV_MTE3_V);
        }
        SetFlag<HardEvent::MTE2_V>(EV_MTE2_V);
        WaitFlag<HardEvent::MTE2_V>(EV_MTE2_V);

        const uint32_t uCount = static_cast<uint32_t>(count);
        if constexpr (sizeof(T) == sizeof(half)) {
            Cast(xf, xLocal, RoundMode::CAST_NONE, uCount);
            Muls(sf, xf, -1.0f, uCount);
            Exp(yf, sf, uCount);
            Adds(yf, yf, 1.0f, uCount);
            Div(xf, xf, yf, uCount);
            Cast(yLocal, xf, RoundMode::CAST_RINT, uCount);
        } else {
            Muls(sf, xLocal, -1.0f, uCount);
            Exp(yf, sf, uCount);
            Adds(yf, yf, 1.0f, uCount);
            Div(yLocal, xLocal, yf, uCount);
        }

        SetFlag<HardEvent::V_MTE3>(EV_V_MTE3);
        WaitFlag<HardEvent::V_MTE3>(EV_V_MTE3);
        CopyOut(yLocal, offset, count);

        if (i + 1 < tileNum) {
            // WAR: 下一 tile 的 CopyIn 会覆盖 xLocal，必须等本 tile 的 V 计算读完。
            SetFlag<HardEvent::V_MTE2>(EV_V_MTE2);
            WaitFlag<HardEvent::V_MTE2>(EV_V_MTE2);
            SetFlag<HardEvent::MTE3_V>(EV_MTE3_V);
            int64_t nextCount = blockLength_ - (offset + tileElems);
            if (nextCount > tileElems) {
                nextCount = tileElems;
            }
            CopyIn(xLocal, offset + tileElems, nextCount);
        }
    }
}

} // namespace NsSilu
#endif // SILU_H
