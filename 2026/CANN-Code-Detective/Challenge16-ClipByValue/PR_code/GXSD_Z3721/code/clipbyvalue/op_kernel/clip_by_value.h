/*!
 * \file clip_by_value.h
 * \brief ClipByValue 算子 kernel 类定义
 *
 * 语义（与 samples/reference.py 一致，三输入同形状、逐元素）：
 *   y = max(min(x, clip_value_max), clip_value_min)
 *
 * 本题数据量小（16K 量级元素），kernel 耗时以固定开销为主，实现上尽量缩短关键路径：
 *   1. 不使用 TPipe / TQue：四个缓冲（x / clip_value_min / clip_value_max / y）在 UB 中
 *      静态排布，同步只用硬事件，减少队列管理与多余事件；
 *   2. tiling 标量字段按 __gm__ 指针只读一次（totalNum 由入口读入后传参，
 *      blockFactor 在 Init 读一次）；每核数据不超过单 tile 容量时连 ubFactor 都不读；
 *   3. 计算只有 Min / Max 两条向量指令。裁剪结果必为三个输入操作数之一，没有舍入，
 *      所以 fp16 直接在 fp16 域比较即可，与参考实现的 float64 中间计算逐位一致。
 *      Min 原地覆盖 x（dst 与 src0 完全重叠），Max 写入输出缓冲；
 *   4. 搬运：host 侧按 32B 对齐切分，对齐的 tile 走 DataCopy 对齐搬运；只有总元素数
 *      不是 32B 整数倍时，最后一个 tile 才退回 DataCopyPad（补零区不写回）；
 *   5. 多 tile 时，下一个 tile 的拷入与本 tile 的拷出重叠（MTE2 与 MTE3 并行）。
 */

#ifndef CLIPBYVALUE_H
#define CLIPBYVALUE_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "clip_by_value_tiling_data.h"
#include "clip_by_value_tiling_key.h"

namespace NsClipByValue {

using namespace AscendC;

constexpr int64_t UB_ALIGN_BYTES = 32;           // UB / GM 对齐粒度（字节）
constexpr int64_t UB_SIZE_BYTES = 192 * 1024;    // Ascend910B 单核 UB 容量（字节）
constexpr int64_t UB_RESERVED_BYTES = 4096;      // 预留余量
constexpr int64_t TENSOR_BUFFER_NUM = 4;         // x / clip_value_min / clip_value_max / y

// 同步事件（同一对流水上使用不同事件号，避免复用）
constexpr event_t EV_MTE2_V = EVENT_ID0;   // 输入搬运完成，向量可读
constexpr event_t EV_V_MTE3 = EVENT_ID1;   // 计算完成，输出可搬出
constexpr event_t EV_V_MTE2 = EVENT_ID2;   // 向量已读完输入缓冲，可被下一个 tile 覆盖
constexpr event_t EV_MTE3_V = EVENT_ID3;   // 输出缓冲已被搬出，可被下一个 tile 覆盖
constexpr event_t EV_MTE3_S = EVENT_ID4;   // kernel 出口：写回完成

template <typename T>
__aicore__ inline constexpr int64_t ElemPerBlock()
{
    return UB_ALIGN_BYTES / static_cast<int64_t>(sizeof(T));
}

// 单 tile 元素数上限：4 个缓冲 + 预留不得超出 UB
template <typename T>
__aicore__ inline constexpr int64_t MaxTileElems()
{
    return (UB_SIZE_BYTES - UB_RESERVED_BYTES) / (TENSOR_BUFFER_NUM * static_cast<int64_t>(sizeof(T)));
}

template <typename T>
class ClipByValue {
public:
    __aicore__ inline ClipByValue(){};

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR clip_value_min, GM_ADDR clip_value_max, GM_ADDR y,
                                const __gm__ ClipByValueTilingData* tilingData, int64_t totalNum);
    __aicore__ inline void Process();

private:
    __aicore__ inline void CopyIn(const LocalTensor<T>& xLocal, const LocalTensor<T>& minLocal, const LocalTensor<T>& maxLocal,
                                  int64_t offset, int64_t count);
    __aicore__ inline void CopyOut(const LocalTensor<T>& yLocal, int64_t offset, int64_t count);

private:
    GlobalTensor<T> xGm_;
    GlobalTensor<T> minGm_;
    GlobalTensor<T> maxGm_;
    GlobalTensor<T> yGm_;
    const __gm__ ClipByValueTilingData* tilingData_ = nullptr;
    int64_t blockLength_ = 0;   // 本核负责的元素数
};

template <typename T>
__aicore__ inline void ClipByValue<T>::Init(GM_ADDR x, GM_ADDR clip_value_min, GM_ADDR clip_value_max, GM_ADDR y,
                                            const __gm__ ClipByValueTilingData* tilingData, int64_t totalNum)
{
    tilingData_ = tilingData;
    // 本核负责区间 [start, start + blockLength)，起点 = blockIdx * blockFactor（host 已按 32B 对齐）
    const int64_t start = static_cast<int64_t>(GetBlockIdx()) * tilingData->blockFactor;
    const int64_t remain = totalNum - start;
    blockLength_ = (remain < 0) ? 0 : ((remain > tilingData->blockFactor) ? tilingData->blockFactor : remain);

    __gm__ T* xBase = reinterpret_cast<__gm__ T*>(x) + start;
    __gm__ T* minBase = reinterpret_cast<__gm__ T*>(clip_value_min) + start;
    __gm__ T* maxBase = reinterpret_cast<__gm__ T*>(clip_value_max) + start;
    __gm__ T* yBase = reinterpret_cast<__gm__ T*>(y) + start;
    xGm_.SetGlobalBuffer(xBase, blockLength_);
    minGm_.SetGlobalBuffer(minBase, blockLength_);
    maxGm_.SetGlobalBuffer(maxBase, blockLength_);
    yGm_.SetGlobalBuffer(yBase, blockLength_);
}

template <typename T>
__aicore__ inline void ClipByValue<T>::CopyIn(const LocalTensor<T>& xLocal, const LocalTensor<T>& minLocal,
                                              const LocalTensor<T>& maxLocal, int64_t offset, int64_t count)
{
    const int64_t elemPerBlock = ElemPerBlock<T>();
    const int64_t alignCount = ((count + elemPerBlock - 1) / elemPerBlock) * elemPerBlock;
    if (alignCount == count) {
        // 32B 对齐：对齐搬运；总量较大时拆成 8 个 burst（同一笔描述符内顺序传输）
        const int64_t totalBlocks = alignCount / elemPerBlock;   // 32B 块数
        int64_t bursts = 1;
        if (totalBlocks >= 8 && totalBlocks % 8 == 0) {
            bursts = 8;
        }
        const DataCopyParams copyParams(static_cast<uint16_t>(bursts),
                                        static_cast<uint16_t>(totalBlocks / bursts), 0, 0);
        DataCopy(xLocal, xGm_[offset], copyParams);
        DataCopy(minLocal, minGm_[offset], copyParams);
        DataCopy(maxLocal, maxGm_[offset], copyParams);
    } else {
        // 尾块：右侧补 0 到 32B（DataCopyPadExtParams 的 padding 单位是元素个数），补零区不写回
        const DataCopyExtParams copyParams(1, static_cast<uint32_t>(count * static_cast<int64_t>(sizeof(T))), 0, 0, 0);
        const DataCopyPadExtParams<T> padParams(true, 0, static_cast<uint8_t>(alignCount - count), static_cast<T>(0));
        DataCopyPad(xLocal, xGm_[offset], copyParams, padParams);
        DataCopyPad(minLocal, minGm_[offset], copyParams, padParams);
        DataCopyPad(maxLocal, maxGm_[offset], copyParams, padParams);
    }
}

template <typename T>
__aicore__ inline void ClipByValue<T>::CopyOut(const LocalTensor<T>& yLocal, int64_t offset, int64_t count)
{
    const int64_t elemPerBlock = ElemPerBlock<T>();
    const int64_t alignCount = ((count + elemPerBlock - 1) / elemPerBlock) * elemPerBlock;
    if (alignCount == count) {
        const int64_t totalBlocks = alignCount / elemPerBlock;   // 32B 块数
        int64_t bursts = 1;
        if (totalBlocks >= 8 && totalBlocks % 8 == 0) {
            bursts = 8;
        }
        const DataCopyParams copyParams(static_cast<uint16_t>(bursts),
                                        static_cast<uint16_t>(totalBlocks / bursts), 0, 0);
        DataCopy(yGm_[offset], yLocal, copyParams);
    } else {
        // 只写 count 个元素（尾块不越界写 GM）
        const DataCopyExtParams copyParams(1, static_cast<uint32_t>(count * static_cast<int64_t>(sizeof(T))), 0, 0, 0);
        DataCopyPad(yGm_[offset], yLocal, copyParams);
    }
}

template <typename T>
__aicore__ inline void ClipByValue<T>::Process()
{
    if (blockLength_ <= 0) {
        return;   // 空核
    }

    // 单 tile 元素数上限：4 个缓冲不超出 UB（host tiling 的 ubFactor 与该上限再取小）
    int64_t tileElems = MaxTileElems<T>();
    const int64_t elemPerBlock = ElemPerBlock<T>();
    if (blockLength_ > tileElems) {
        // 多 tile 才需要读 host tiling 的 ubFactor
        const int64_t ubFactor = tilingData_->ubFactor;
        if (ubFactor > 0 && ubFactor < tileElems) {
            tileElems = ubFactor;
        }
    }
    if (tileElems < elemPerBlock) {
        tileElems = elemPerBlock;
    }
    tileElems = (tileElems / elemPerBlock) * elemPerBlock;

    const int64_t tileBytes = tileElems * static_cast<int64_t>(sizeof(T));
    const int64_t tileNum = (blockLength_ + tileElems - 1) / tileElems;

    // UB 静态排布：x | clip_value_min | clip_value_max | y（各 tileElems 个元素，32B 对齐）
    const LocalTensor<T> xLocal(TPosition::VECIN, 0, static_cast<uint32_t>(tileElems));
    const LocalTensor<T> minLocal(TPosition::VECIN, static_cast<uint32_t>(tileBytes), static_cast<uint32_t>(tileElems));
    const LocalTensor<T> maxLocal(TPosition::VECIN, static_cast<uint32_t>(2 * tileBytes), static_cast<uint32_t>(tileElems));
    const LocalTensor<T> yLocal(TPosition::VECOUT, static_cast<uint32_t>(3 * tileBytes), static_cast<uint32_t>(tileElems));

    // 第一个 tile 先搬入；之后每个 tile 由上一轮的预取搬入（每 tile 只搬一次）
    CopyIn(xLocal, minLocal, maxLocal, 0, (blockLength_ < tileElems) ? blockLength_ : tileElems);

    for (int64_t i = 0; i < tileNum; ++i) {
        const int64_t offset = i * tileElems;
        int64_t count = blockLength_ - offset;
        if (count > tileElems) {
            count = tileElems;
        }

        // 输入就绪后计算：y = max(min(x, clip_value_max), clip_value_min)
        SetFlag<HardEvent::MTE2_V>(EV_MTE2_V);
        WaitFlag<HardEvent::MTE2_V>(EV_MTE2_V);
        if (i > 0) {
            // 上一个 tile 的输出缓冲已被搬出，可以被本次计算覆盖
            WaitFlag<HardEvent::MTE3_V>(EV_MTE3_V);
        }

        Min(xLocal, xLocal, maxLocal, static_cast<int32_t>(count));
        Max(yLocal, xLocal, minLocal, static_cast<int32_t>(count));

        if (i + 1 < tileNum) {
            // 向量已读完输入缓冲：先把下一个 tile 搬入，再搬出本 tile（MTE2 与 MTE3 重叠）
            SetFlag<HardEvent::V_MTE2>(EV_V_MTE2);
            WaitFlag<HardEvent::V_MTE2>(EV_V_MTE2);
            int64_t nextCount = blockLength_ - (offset + tileElems);
            if (nextCount > tileElems) {
                nextCount = tileElems;
            }
            CopyIn(xLocal, minLocal, maxLocal, offset + tileElems, nextCount);
        }

        SetFlag<HardEvent::V_MTE3>(EV_V_MTE3);
        WaitFlag<HardEvent::V_MTE3>(EV_V_MTE3);
        CopyOut(yLocal, offset, count);
        if (i + 1 < tileNum) {
            SetFlag<HardEvent::MTE3_V>(EV_MTE3_V);
        }
    }
}

} // namespace NsClipByValue
#endif // CLIPBYVALUE_H
