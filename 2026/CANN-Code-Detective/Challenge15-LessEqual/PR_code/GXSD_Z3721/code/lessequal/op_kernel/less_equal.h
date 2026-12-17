/*!
 * \file less_equal.h
 * \brief LessEqual kernel: static UB layout, Compare -> Select -> Cast(uint8)
 *
 * y = (x1 <= x2) ? 1 : 0（uint8 输出，逐元素）
 *
 * 与 v4core 的 TPipe/TQue 版语义一致，但去掉队列管理：
 *   - 输入/输出/临时缓冲在 UB 中按 32B 边界静态排布；
 *   - 同步只用 3 个硬事件（MTE2_V / V_MTE3 / MTE3_V）；
 *   - host 按 32B 对齐切分，对齐 tile 走单 burst DataCopy，尾块走 DataCopyPad；
 *   - 计算仍是 Compare(LE) -> Duplicate(1) -> Select(0) -> Cast(uint8)，
 *     读出 count 向上对齐到 256B repeat 粒度，补零区不写回 GM。
 */

#ifndef LESSEQUAL_H
#define LESSEQUAL_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "less_equal_tiling_data.h"
#include "less_equal_tiling_key.h"

namespace NsLessEqual {

using namespace AscendC;

constexpr int64_t UB_ALIGN_BYTES = 32;          // UB / GM 对齐粒度（字节）
constexpr int64_t UB_SIZE_BYTES = 192 * 1024;   // Ascend910B 单核 UB 容量（字节）
constexpr int64_t UB_RESERVED_BYTES = 4096;     // 预留余量
constexpr int64_t REPEAT_BYTES = 256;           // Compare/Select 单次 repeat 字节数

constexpr event_t EV_MTE2_V = EVENT_ID0;   // 输入搬运完成，向量可读
constexpr event_t EV_V_MTE3 = EVENT_ID1;   // 计算完成，输出可搬出
constexpr event_t EV_MTE3_V = EVENT_ID2;   // 输出缓冲已被搬出，可被下一次计算覆盖

__aicore__ inline int64_t AlignUp(int64_t value, int64_t align)
{
    return (value + align - 1) / align * align;
}

// 单 tile 元素数上限（保守估计每元素字节数，掩码按 1 字节计入）
template <typename T>
__aicore__ inline constexpr int64_t MaxTileElems()
{
    return (UB_SIZE_BYTES - UB_RESERVED_BYTES) / (2 * static_cast<int64_t>(sizeof(T)) + 6);
}

template <typename T>
class LessEqual {
public:
    __aicore__ inline LessEqual() {}

    __aicore__ inline void Init(GM_ADDR x1, GM_ADDR x2, GM_ADDR y,
                                const __gm__ LessEqualTilingData* tilingData, int64_t totalNum);
    __aicore__ inline void Process();

private:
    __aicore__ inline void CopyIn(const LocalTensor<T>& x1Local, const LocalTensor<T>& x2Local,
                                  int64_t offset, int64_t count);
    __aicore__ inline void CopyOut(const LocalTensor<uint8_t>& yLocal, int64_t offset, int64_t count);

private:
    GlobalTensor<T> x1Gm_;
    GlobalTensor<T> x2Gm_;
    GlobalTensor<uint8_t> yGm_;
    const __gm__ LessEqualTilingData* tilingData_ = nullptr;
    int64_t blockLength_ = 0;
};

template <typename T>
__aicore__ inline void LessEqual<T>::Init(GM_ADDR x1, GM_ADDR x2, GM_ADDR y,
                                          const __gm__ LessEqualTilingData* tilingData, int64_t totalNum)
{
    tilingData_ = tilingData;
    const int64_t start = static_cast<int64_t>(GetBlockIdx()) * tilingData->blockFactor;
    const int64_t remain = totalNum - start;
    blockLength_ = (remain < 0) ? 0 : ((remain > tilingData->blockFactor) ? tilingData->blockFactor : remain);

    x1Gm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x1) + start, blockLength_);
    x2Gm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x2) + start, blockLength_);
    yGm_.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(y) + start, blockLength_);
}

template <typename T>
__aicore__ inline void LessEqual<T>::CopyIn(const LocalTensor<T>& x1Local, const LocalTensor<T>& x2Local,
                                            int64_t offset, int64_t count)
{
    const int64_t elemPerBlock = UB_ALIGN_BYTES / static_cast<int64_t>(sizeof(T));
    const int64_t alignCount = AlignUp(count, elemPerBlock);
    if (alignCount == count) {
        const int64_t totalBlocks = alignCount / elemPerBlock;
        const DataCopyParams copyParams(1, static_cast<uint16_t>(totalBlocks), 0, 0);
        DataCopy(x1Local, x1Gm_[offset], copyParams);
        DataCopy(x2Local, x2Gm_[offset], copyParams);
    } else {
        const DataCopyExtParams copyParams(1, static_cast<uint32_t>(count * static_cast<int64_t>(sizeof(T))), 0, 0, 0);
        const DataCopyPadExtParams<T> padParams(true, 0, static_cast<uint8_t>(alignCount - count), static_cast<T>(0));
        DataCopyPad(x1Local, x1Gm_[offset], copyParams, padParams);
        DataCopyPad(x2Local, x2Gm_[offset], copyParams, padParams);
    }
}

template <typename T>
__aicore__ inline void LessEqual<T>::CopyOut(const LocalTensor<uint8_t>& yLocal, int64_t offset, int64_t count)
{
    const int64_t alignCount = AlignUp(count, UB_ALIGN_BYTES);
    if (alignCount == count) {
        const int64_t totalBlocks = alignCount / UB_ALIGN_BYTES;
        const DataCopyParams copyParams(1, static_cast<uint16_t>(totalBlocks), 0, 0);
        DataCopy(yGm_[offset], yLocal, copyParams);
    } else {
        const DataCopyExtParams copyParams(1, static_cast<uint32_t>(count), 0, 0, 0);
        DataCopyPad(yGm_[offset], yLocal, copyParams);
    }
}

template <typename T>
__aicore__ inline void LessEqual<T>::Process()
{
    if (blockLength_ <= 0) {
        return;
    }

    int64_t tileElems = MaxTileElems<T>();
    const int64_t ubFactor = tilingData_->ubFactor;
    if (ubFactor > 0 && ubFactor < tileElems) {
        tileElems = ubFactor;
    }
    tileElems = (tileElems / LESSEQUAL_TILE_ALIGN_ELEMENTS) * LESSEQUAL_TILE_ALIGN_ELEMENTS;
    if (tileElems < LESSEQUAL_TILE_ALIGN_ELEMENTS) {
        tileElems = LESSEQUAL_TILE_ALIGN_ELEMENTS;
    }

    const int64_t tBytes = tileElems * static_cast<int64_t>(sizeof(T));
    const int64_t maskBytes = AlignUp((tileElems + 7) / 8, UB_ALIGN_BYTES);
    const int64_t halfBytes = tileElems * 2;

    // UB 静态排布：x1 | x2 | mask | ones(half) | selected(half) | y(uint8)
    int64_t off = 0;
    const LocalTensor<T> x1Local(TPosition::VECIN, static_cast<uint32_t>(off), static_cast<uint32_t>(tileElems));
    off += tBytes;
    const LocalTensor<T> x2Local(TPosition::VECIN, static_cast<uint32_t>(off), static_cast<uint32_t>(tileElems));
    off += tBytes;
    const LocalTensor<uint8_t> mask(TPosition::VECCALC, static_cast<uint32_t>(off),
                                    static_cast<uint32_t>(maskBytes));
    off += maskBytes;
    const LocalTensor<half> ones(TPosition::VECCALC, static_cast<uint32_t>(off), static_cast<uint32_t>(halfBytes));
    off += halfBytes;
    const LocalTensor<half> selected(TPosition::VECCALC, static_cast<uint32_t>(off),
                                     static_cast<uint32_t>(halfBytes));
    off += halfBytes;
    const LocalTensor<uint8_t> yLocal(TPosition::VECOUT, static_cast<uint32_t>(off),
                                      static_cast<uint32_t>(tileElems));

    const int64_t tileNum = (blockLength_ + tileElems - 1) / tileElems;
    const int64_t repeatElems = REPEAT_BYTES / static_cast<int64_t>(sizeof(T));

    for (int64_t i = 0; i < tileNum; ++i) {
        const int64_t offset = i * tileElems;
        int64_t count = blockLength_ - offset;
        if (count > tileElems) {
            count = tileElems;
        }
        const uint32_t uCount = static_cast<uint32_t>(AlignUp(count, repeatElems));

        CopyIn(x1Local, x2Local, offset, count);
        SetFlag<HardEvent::MTE2_V>(EV_MTE2_V);
        WaitFlag<HardEvent::MTE2_V>(EV_MTE2_V);
        if (i > 0) {
            WaitFlag<HardEvent::MTE3_V>(EV_MTE3_V);
        }

        Compare(mask, x1Local, x2Local, CMPMODE::LE, uCount);
        Duplicate(ones, static_cast<half>(1.0f), uCount);
        Select(selected, mask, ones, static_cast<half>(0.0f), SELMODE::VSEL_TENSOR_SCALAR_MODE, uCount);
        Cast(yLocal, selected, RoundMode::CAST_NONE, uCount);

        SetFlag<HardEvent::V_MTE3>(EV_V_MTE3);
        WaitFlag<HardEvent::V_MTE3>(EV_V_MTE3);
        CopyOut(yLocal, offset, count);
        if (i + 1 < tileNum) {
            SetFlag<HardEvent::MTE3_V>(EV_MTE3_V);
        }
    }
}

} // namespace NsLessEqual
#endif // LESSEQUAL_H
