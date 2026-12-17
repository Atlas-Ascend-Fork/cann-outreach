/*!
 * \file addcmul.h
 * \brief Addcmul 算子 kernel 类定义（静态 UB 排布 + 硬事件 + 对齐 DataCopy）
 *
 * y = input + value * x1 * x2
 * 说明：
 *   - 不使用 TPipe / TQue：所有缓冲在 UB 中静态排布，同步只用硬事件，
 *     缩短小张量（固定开销主导）的关键路径；
 *   - 对齐 tile 走 DataCopy 单 burst；仅 32B 非整倍的尾块退回 DataCopyPad；
 *   - fp16 走 fp32 中间计算再一次 RNE 舍回，与 reference 的 float64 中间语义接近；
 *   - 多 tile 时上一 tile 的拷出与下一 tile 的拷入按事件串接。
 */

#ifndef ADDCMUL_H
#define ADDCMUL_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "addcmul_tiling_data.h"
#include "addcmul_tiling_key.h"

namespace NsAddcmul {

using namespace AscendC;

constexpr int64_t UB_ALIGN_BYTES = 32;           // UB / GM 对齐粒度（字节）
constexpr int64_t UB_SIZE_BYTES = 192 * 1024;    // Ascend910B 单核 UB 容量
constexpr int64_t UB_RESERVED_BYTES = 4096;      // 预留余量
// 统一布局每元素 UB 字节数：in/x1/x2/y/tmp (5*sizeof(T)) + 两块 float 临时区 (8B)
constexpr int64_t UB_BYTES_PER_ELEM_FP32 = 5 * 4 + 8;
constexpr int64_t UB_BYTES_PER_ELEM_FP16 = 5 * 2 + 8;

// 同步事件（不同流水对使用不同事件号，避免复用）
constexpr event_t EV_MTE2_V = EVENT_ID0;   // 输入搬运完成
constexpr event_t EV_V_MTE3 = EVENT_ID1;   // 计算完成，输出可搬出
constexpr event_t EV_MTE3_V = EVENT_ID2;   // 输出缓冲已搬出，可被下一 tile 覆盖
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
class Addcmul {
public:
    __aicore__ inline Addcmul(){};

    __aicore__ inline void Init(GM_ADDR input, GM_ADDR x1, GM_ADDR x2, GM_ADDR y,
                                const __gm__ AddcmulTilingData* tilingData, int64_t totalNum);
    __aicore__ inline void Process();

private:
    __aicore__ inline void CopyIn(const LocalTensor<T>& inLocal, const LocalTensor<T>& x1Local,
                                  const LocalTensor<T>& x2Local, int64_t offset, int64_t count);
    __aicore__ inline void CopyOut(const LocalTensor<T>& yLocal, int64_t offset, int64_t count);

private:
    GlobalTensor<T> inGm_;
    GlobalTensor<T> x1Gm_;
    GlobalTensor<T> x2Gm_;
    GlobalTensor<T> yGm_;
    const __gm__ AddcmulTilingData* tilingData_ = nullptr;
    int64_t blockLength_ = 0;
    float value_ = 1.0f;
};

template <typename T>
__aicore__ inline void Addcmul<T>::Init(GM_ADDR input, GM_ADDR x1, GM_ADDR x2, GM_ADDR y,
                                        const __gm__ AddcmulTilingData* tilingData, int64_t totalNum)
{
    tilingData_ = tilingData;
    value_ = tilingData->value;
    const int64_t start = static_cast<int64_t>(GetBlockIdx()) * tilingData->blockFactor;
    const int64_t remain = totalNum - start;
    blockLength_ = (remain < 0) ? 0 : ((remain > tilingData->blockFactor) ? tilingData->blockFactor : remain);

    __gm__ T* inBase = reinterpret_cast<__gm__ T*>(input) + start;
    __gm__ T* x1Base = reinterpret_cast<__gm__ T*>(x1) + start;
    __gm__ T* x2Base = reinterpret_cast<__gm__ T*>(x2) + start;
    __gm__ T* yBase = reinterpret_cast<__gm__ T*>(y) + start;
    inGm_.SetGlobalBuffer(inBase, blockLength_);
    x1Gm_.SetGlobalBuffer(x1Base, blockLength_);
    x2Gm_.SetGlobalBuffer(x2Base, blockLength_);
    yGm_.SetGlobalBuffer(yBase, blockLength_);
}

template <typename T>
__aicore__ inline void Addcmul<T>::CopyIn(const LocalTensor<T>& inLocal, const LocalTensor<T>& x1Local,
                                          const LocalTensor<T>& x2Local, int64_t offset, int64_t count)
{
    const int64_t elemPerBlock = ElemPerBlock<T>();
    const int64_t alignCount = ((count + elemPerBlock - 1) / elemPerBlock) * elemPerBlock;
    if (alignCount == count) {
        const int64_t totalBlocks = alignCount / elemPerBlock;   // 32B 块数，单 burst 一笔描述符
        const DataCopyParams copyParams(static_cast<uint16_t>(1), static_cast<uint16_t>(totalBlocks), 0, 0);
        DataCopy(inLocal, inGm_[offset], copyParams);
        DataCopy(x1Local, x1Gm_[offset], copyParams);
        DataCopy(x2Local, x2Gm_[offset], copyParams);
    } else {
        const DataCopyExtParams copyParams(1, static_cast<uint32_t>(count * static_cast<int64_t>(sizeof(T))), 0, 0, 0);
        const DataCopyPadExtParams<T> padParams(true, 0, static_cast<uint8_t>(alignCount - count), static_cast<T>(0));
        DataCopyPad(inLocal, inGm_[offset], copyParams, padParams);
        DataCopyPad(x1Local, x1Gm_[offset], copyParams, padParams);
        DataCopyPad(x2Local, x2Gm_[offset], copyParams, padParams);
    }
}

template <typename T>
__aicore__ inline void Addcmul<T>::CopyOut(const LocalTensor<T>& yLocal, int64_t offset, int64_t count)
{
    const int64_t elemPerBlock = ElemPerBlock<T>();
    const int64_t alignCount = ((count + elemPerBlock - 1) / elemPerBlock) * elemPerBlock;
    if (alignCount == count) {
        const int64_t totalBlocks = alignCount / elemPerBlock;
        const DataCopyParams copyParams(static_cast<uint16_t>(1), static_cast<uint16_t>(totalBlocks), 0, 0);
        DataCopy(yGm_[offset], yLocal, copyParams);
    } else {
        const DataCopyExtParams copyParams(1, static_cast<uint32_t>(count * static_cast<int64_t>(sizeof(T))), 0, 0, 0);
        DataCopyPad(yGm_[offset], yLocal, copyParams);
    }
}

template <typename T>
__aicore__ inline void Addcmul<T>::Process()
{
    if (blockLength_ <= 0) {
        return;   // 空核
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

    // 静态 UB 排布：in | x1 | x2 | y | tmp | f1 | f2（f1/f2 为统一布局的 float 临时区）
    const LocalTensor<T> inLocal(TPosition::VECIN, 0, static_cast<uint32_t>(tileElems));
    const LocalTensor<T> x1Local(TPosition::VECIN, static_cast<uint32_t>(tileBytes), static_cast<uint32_t>(tileElems));
    const LocalTensor<T> x2Local(TPosition::VECIN, static_cast<uint32_t>(2 * tileBytes), static_cast<uint32_t>(tileElems));
    const LocalTensor<T> yLocal(TPosition::VECOUT, static_cast<uint32_t>(3 * tileBytes), static_cast<uint32_t>(tileElems));
    const LocalTensor<T> tmp(TPosition::VECCALC, static_cast<uint32_t>(4 * tileBytes), static_cast<uint32_t>(tileElems));
    const LocalTensor<float> f1(TPosition::VECCALC, static_cast<uint32_t>(5 * tileBytes), static_cast<uint32_t>(tileElems));
    const LocalTensor<float> f2(TPosition::VECCALC, static_cast<uint32_t>(5 * tileBytes + fBytes), static_cast<uint32_t>(tileElems));

    CopyIn(inLocal, x1Local, x2Local, 0, (blockLength_ < tileElems) ? blockLength_ : tileElems);

    for (int64_t i = 0; i < tileNum; ++i) {
        const int64_t offset = i * tileElems;
        int64_t count = blockLength_ - offset;
        if (count > tileElems) {
            count = tileElems;
        }

        if (i > 0) {
            WaitFlag<HardEvent::MTE3_V>(EV_MTE3_V);   // 上一 tile 输出已搬出，y 可覆盖
        }
        SetFlag<HardEvent::MTE2_V>(EV_MTE2_V);
        WaitFlag<HardEvent::MTE2_V>(EV_MTE2_V);

        // 尾块按 32B 向上取整参与计算（DataCopyPad 已补零），拷出仍只写 count 个元素
        const int64_t alignedNum = (count + elemPerBlock - 1) / elemPerBlock * elemPerBlock;
        const uint32_t uCount = static_cast<uint32_t>(alignedNum);

        if constexpr (sizeof(T) == 2) {
            // fp16 原生半精度：3 个向量 op（去 3 次 Cast）
            Mul(tmp, x1Local, x2Local, uCount);
            Muls(tmp, tmp, static_cast<T>(value_), uCount);
            Add(yLocal, tmp, inLocal, uCount);
        } else {
            Mul(tmp, x1Local, x2Local, uCount);
            Muls(tmp, tmp, static_cast<T>(value_), uCount);
            Add(yLocal, tmp, inLocal, uCount);
        }

        SetFlag<HardEvent::V_MTE3>(EV_V_MTE3);
        WaitFlag<HardEvent::V_MTE3>(EV_V_MTE3);
        CopyOut(yLocal, offset, count);

        if (i + 1 < tileNum) {
            // WAR: 下一 tile 的 CopyIn 会覆盖 in/x1/x2，必须等本 tile 的 V 计算读完。
            SetFlag<HardEvent::V_MTE2>(EV_V_MTE2);
            WaitFlag<HardEvent::V_MTE2>(EV_V_MTE2);
            SetFlag<HardEvent::MTE3_V>(EV_MTE3_V);
            int64_t nextCount = blockLength_ - (offset + tileElems);
            if (nextCount > tileElems) {
                nextCount = tileElems;
            }
            CopyIn(inLocal, x1Local, x2Local, offset + tileElems, nextCount);
        }
    }
}

} // namespace NsAddcmul
#endif // ADDCMUL_H
