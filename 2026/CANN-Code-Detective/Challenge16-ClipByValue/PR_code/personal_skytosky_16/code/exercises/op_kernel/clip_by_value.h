/*!
 * \file clip_by_value.h
 * \brief ClipByValue kernel（skytosky 独立实现，差异化技术路线）
 *
 * 计算 y = max(min(x, clip_value_max), clip_value_min)，逐元素数值裁剪，
 * 输入输出同 dtype（fp32 / fp16）、同形状，ND 布局，不支持广播。
 *
 * 本实现路线：
 *   1) 三条 VECIN 队列（x / clip_value_min / clip_value_max）+ 一条 VECOUT
 *      队列，双缓冲 Double Buffer；
 *   2) 复用第 13 期 PASS 的 Min/Max 张量-张量指令连续两次裁剪：
 *      先 Min(y, x, clipMax) 做上界裁剪，再 Max(y, y, clipMin) 做下界裁剪；
 *   3) **输出 Tensor 直接复用为中间结果**（Min 的结果落在 yLocal 上，
 *      Max 原地读 yLocal），全程无需临时 Tensor / TBuf，UB 预算只有
 *      4 条队列 × BUFFER_NUM × sizeof(T)（fp32 32B/元素、fp16 16B/元素），
 *      单核可承载更大的 tile；
 *   4) 与第 15 期相同的窗口切分：单核目标 16384 元素，窗口按 256 元素
 *      粒度对齐，对齐段 DataCopy 快路径、尾段 DataCopyPad 只搬运有效字节；
 *   5) 裁剪次序与 torch.clamp 一致：先上界后下界。当 clip_value_min >
 *      clip_value_max 时结果收敛为 clip_value_min，不会产生未定义值。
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
constexpr int64_t GRAN_ELEMS = 256;   /* 窗口/tile 的 256 元素对齐粒度 */
constexpr int64_t COPY_ALIGN_BYTES = 32;

template <typename T>
class ClipByValue {
public:
    __aicore__ inline ClipByValue(){};

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR clipValueMin, GM_ADDR clipValueMax, GM_ADDR y,
        const ClipByValueTilingData* tilingData)
    {
        int64_t total = static_cast<int64_t>(tilingData->totalNum);
        int64_t rank = static_cast<int64_t>(GetBlockIdx());
        winBase_ = rank * static_cast<int64_t>(tilingData->blockFactor);
        winSize_ = 0;
        if (winBase_ < total) {
            int64_t rest = total - winBase_;
            int64_t span = static_cast<int64_t>(tilingData->blockFactor);
            winSize_ = rest < span ? rest : span;
        }
        tileSpan_ = static_cast<uint32_t>(tilingData->ubFactor);

        gmX_.SetGlobalBuffer((__gm__ T*)x, total);
        gmClipMin_.SetGlobalBuffer((__gm__ T*)clipValueMin, total);
        gmClipMax_.SetGlobalBuffer((__gm__ T*)clipValueMax, total);
        gmY_.SetGlobalBuffer((__gm__ T*)y, total);

        /* 4 条队列 × BUFFER_NUM × sizeof(T)：无临时缓冲，UB 预算最省 */
        pipe_.InitBuffer(queueX_, BUFFER_NUM, tileSpan_ * sizeof(T));
        pipe_.InitBuffer(queueClipMin_, BUFFER_NUM, tileSpan_ * sizeof(T));
        pipe_.InitBuffer(queueClipMax_, BUFFER_NUM, tileSpan_ * sizeof(T));
        pipe_.InitBuffer(queueY_, BUFFER_NUM, tileSpan_ * sizeof(T));
    }

    __aicore__ inline void Process()
    {
        if (winSize_ <= 0 || tileSpan_ <= 0) {
            return;
        }
        for (int64_t off = 0; off < winSize_; off += tileSpan_) {
            int64_t rest = winSize_ - off;
            uint32_t cnt = rest < static_cast<int64_t>(tileSpan_) ? static_cast<uint32_t>(rest) : tileSpan_;
            CopyIn(winBase_ + off, cnt);
            Compute(cnt);
            CopyOut(winBase_ + off, cnt);
        }
    }

private:
    __aicore__ inline bool CopyAligned(int64_t gmOff, uint32_t cnt) const
    {
        return (gmOff * static_cast<int64_t>(sizeof(T))) % COPY_ALIGN_BYTES == 0 &&
               (static_cast<int64_t>(cnt) * static_cast<int64_t>(sizeof(T))) % COPY_ALIGN_BYTES == 0;
    }

    __aicore__ inline void CopyIn(int64_t gmOff, uint32_t cnt)
    {
        LocalTensor<T> lx = queueX_.template AllocTensor<T>();
        LocalTensor<T> lmin = queueClipMin_.template AllocTensor<T>();
        LocalTensor<T> lmax = queueClipMax_.template AllocTensor<T>();
        if (CopyAligned(gmOff, cnt)) {
            DataCopy(lx, gmX_[gmOff], cnt);
            DataCopy(lmin, gmClipMin_[gmOff], cnt);
            DataCopy(lmax, gmClipMax_[gmOff], cnt);
        } else {
            /* 尾段：DataCopyPad 只搬运 cnt*sizeof(T) 有效字节，不越界 */
            DataCopyExtParams tail;
            tail.blockCount = 1;
            tail.blockLen = cnt * static_cast<uint32_t>(sizeof(T));
            tail.srcStride = 0;
            tail.dstStride = 0;
            DataCopyPadExtParams<T> padCfg;
            padCfg.isPad = false;
            padCfg.leftPadding = 0;
            padCfg.rightPadding = 0;
            DataCopyPad(lx, gmX_[gmOff], tail, padCfg);
            DataCopyPad(lmin, gmClipMin_[gmOff], tail, padCfg);
            DataCopyPad(lmax, gmClipMax_[gmOff], tail, padCfg);
        }
        queueX_.template EnQue<T>(lx);
        queueClipMin_.template EnQue<T>(lmin);
        queueClipMax_.template EnQue<T>(lmax);
    }

    __aicore__ inline void Compute(uint32_t cnt)
    {
        LocalTensor<T> lx = queueX_.template DeQue<T>();
        LocalTensor<T> lmin = queueClipMin_.template DeQue<T>();
        LocalTensor<T> lmax = queueClipMax_.template DeQue<T>();
        LocalTensor<T> ly = queueY_.template AllocTensor<T>();

        /* 两次裁剪，输出 Tensor 复用为中间结果，无需 TBuf：
         * 1) 上界：ly = min(x, clipValueMax)
         * 2) 下界：ly = max(ly, clipValueMin)（原地读 ly） */
        Min<T>(ly, lx, lmax, cnt);
        Max<T>(ly, ly, lmin, cnt);

        queueY_.template EnQue<T>(ly);
        queueX_.template FreeTensor<T>(lx);
        queueClipMin_.template FreeTensor<T>(lmin);
        queueClipMax_.template FreeTensor<T>(lmax);
    }

    __aicore__ inline void CopyOut(int64_t gmOff, uint32_t cnt)
    {
        LocalTensor<T> ly = queueY_.template DeQue<T>();
        if (CopyAligned(gmOff, cnt)) {
            DataCopy(gmY_[gmOff], ly, cnt);
        } else {
            DataCopyExtParams tail;
            tail.blockCount = 1;
            tail.blockLen = cnt * static_cast<uint32_t>(sizeof(T));
            tail.srcStride = 0;
            tail.dstStride = 0;
            DataCopyPad(gmY_[gmOff], ly, tail);
        }
        queueY_.template FreeTensor<T>(ly);
    }

private:
    TPipe pipe_;
    TQue<QuePosition::VECIN, BUFFER_NUM> queueX_;
    TQue<QuePosition::VECIN, BUFFER_NUM> queueClipMin_;
    TQue<QuePosition::VECIN, BUFFER_NUM> queueClipMax_;
    TQue<QuePosition::VECOUT, BUFFER_NUM> queueY_;
    GlobalTensor<T> gmX_;
    GlobalTensor<T> gmClipMin_;
    GlobalTensor<T> gmClipMax_;
    GlobalTensor<T> gmY_;
    int64_t winBase_ = 0;
    int64_t winSize_ = 0;
    uint32_t tileSpan_ = 0;
};

} // namespace NsClipByValue
#endif // CLIPBYVALUE_H
