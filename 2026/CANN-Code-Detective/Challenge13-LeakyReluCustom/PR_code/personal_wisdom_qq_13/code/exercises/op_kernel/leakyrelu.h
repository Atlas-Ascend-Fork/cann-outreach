/*!
 * \file leakyrelu.h
 * \brief LeakyReLU kernel 执行器（wisdom_qq 独立实现）
 *
 * 调度：host 按 coreSpan 切连续窗口（末核兜不完整粒度块），
 * 核内按 tileSpan 双缓冲分批往返；整 tile 对齐 DataCopy、
 * 末批 DataCopyPad 精确搬运。
 *
 * 计算分解（标量乘 Muls 替代常见的 α 广播 Duplicate + Mul）：
 *   pos   = max(x, 0)        —— Max
 *   neg   = min(x, 0)        —— Min
 *   scale = α · neg          —— Muls（标量乘，α 来自 tilingData，全分离寄存器，
 *                               无原地写、无中间量复用，fp16 精度与平台基准一致）
 *   y     = pos + scale      —— Add
 */

#ifndef LEAKYRELU_WQ_IMPL_H
#define LEAKYRELU_WQ_IMPL_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "leakyrelu_tiling_data.h"
#include "leakyrelu_tiling_key.h"

namespace WqActImpl {

using namespace AscendC;

constexpr uint32_t PIPE_DEPTH = 2;

template <typename T>
class LeakyReluExecutor {
public:
    __aicore__ inline LeakyReluExecutor() {}

    __aicore__ inline void Begin(GM_ADDR x, GM_ADDR y, const LeakyreluTilingData* td)
    {
        int64_t rank = static_cast<int64_t>(GetBlockIdx());
        winBase_ = rank * static_cast<int64_t>(td->coreSpan);
        winSize_ = 0;
        if (winBase_ < static_cast<int64_t>(td->numElems)) {
            int64_t rest = static_cast<int64_t>(td->numElems) - winBase_;
            winSize_ = rest < static_cast<int64_t>(td->coreSpan) ? rest : static_cast<int64_t>(td->coreSpan);
        }
        tileSpan_ = td->tileSpan;
        slope_ = td->slope;

        gmX_.SetGlobalBuffer((__gm__ T*)x, static_cast<int64_t>(td->numElems));
        gmY_.SetGlobalBuffer((__gm__ T*)y, static_cast<int64_t>(td->numElems));

        pipe_.InitBuffer(linkIn_, PIPE_DEPTH, tileSpan_ * sizeof(T));
        pipe_.InitBuffer(linkOut_, PIPE_DEPTH, tileSpan_ * sizeof(T));
        pipe_.InitBuffer(bufZero_, tileSpan_ * sizeof(T));   /* 常量 0 广播源 */
        pipe_.InitBuffer(bufPos_, tileSpan_ * sizeof(T));    /* max(x,0) 暂存 */
        pipe_.InitBuffer(bufNeg_, tileSpan_ * sizeof(T));    /* min(x,0) 暂存 */
        pipe_.InitBuffer(bufScaled_, tileSpan_ * sizeof(T)); /* α·min(x,0) 暂存 */
    }

    __aicore__ inline void Run()
    {
        if (winSize_ <= 0 || tileSpan_ <= 0) {
            return;  /* 空张量 / 冗余核 */
        }
        for (int64_t off = 0; off < winSize_; off += tileSpan_) {
            int64_t rest = winSize_ - off;
            uint32_t cnt = rest < static_cast<int64_t>(tileSpan_) ? static_cast<uint32_t>(rest) : tileSpan_;
            Fetch(winBase_ + off, cnt);
            Activate(cnt);
            Commit(winBase_ + off, cnt);
        }
    }

private:
    __aicore__ inline bool AlignedBulk(uint32_t cnt) const
    {
        return cnt == tileSpan_;
    }

    __aicore__ inline void Fetch(int64_t gmOff, uint32_t cnt)
    {
        LocalTensor<T> lx = linkIn_.template AllocTensor<T>();
        if (AlignedBulk(cnt)) {
            DataCopy(lx, gmX_[gmOff], cnt);
        } else {
            DataCopyExtParams tail;
            tail.blockCount = 1;
            tail.blockLen = cnt * static_cast<uint32_t>(sizeof(T));
            tail.srcStride = 0;
            tail.dstStride = 0;
            DataCopyPadExtParams<T> padCfg;
            padCfg.isPad = false;  /* CANN 9.0.0 无 padValue 成员 */
            padCfg.rightPadding = 0;
            padCfg.leftPadding = 0;
            DataCopyPad(lx, gmX_[gmOff], tail, padCfg);
        }
        linkIn_.template EnQue<T>(lx);
    }

    __aicore__ inline void Activate(uint32_t cnt)
    {
        LocalTensor<T> lx = linkIn_.template DeQue<T>();
        LocalTensor<T> ly = linkOut_.template AllocTensor<T>();
        LocalTensor<T> zero = bufZero_.Get<T>();
        LocalTensor<T> pos = bufPos_.Get<T>();
        LocalTensor<T> neg = bufNeg_.Get<T>();
        LocalTensor<T> scaled = bufScaled_.Get<T>();

        Duplicate<T>(zero, static_cast<T>(0), cnt);
        Max<T>(pos, lx, zero, cnt);                          /* pos = max(x, 0) */
        Min<T>(neg, lx, zero, cnt);                          /* neg = min(x, 0) */
        Muls<T>(scaled, neg, slope_, cnt);                   /* scaled = α·min(x, 0) */
        Add<T>(ly, pos, scaled, cnt);                        /* y = pos + scaled */

        linkOut_.template EnQue<T>(ly);
        linkIn_.template FreeTensor<T>(lx);
    }

    __aicore__ inline void Commit(int64_t gmOff, uint32_t cnt)
    {
        LocalTensor<T> ly = linkOut_.template DeQue<T>();
        if (AlignedBulk(cnt)) {
            DataCopy(gmY_[gmOff], ly, cnt);
        } else {
            DataCopyExtParams tail;
            tail.blockCount = 1;
            tail.blockLen = cnt * static_cast<uint32_t>(sizeof(T));
            tail.srcStride = 0;
            tail.dstStride = 0;
            DataCopyPad(gmY_[gmOff], ly, tail);
        }
        linkOut_.template FreeTensor<T>(ly);
    }

private:
    TPipe pipe_;
    TQue<QuePosition::VECIN, PIPE_DEPTH> linkIn_;
    TQue<QuePosition::VECOUT, PIPE_DEPTH> linkOut_;
    TBuf<QuePosition::VECCALC> bufZero_;
    TBuf<QuePosition::VECCALC> bufPos_;
    TBuf<QuePosition::VECCALC> bufNeg_;
    TBuf<QuePosition::VECCALC> bufScaled_;
    GlobalTensor<T> gmX_;
    GlobalTensor<T> gmY_;
    int64_t winBase_ = 0;
    int64_t winSize_ = 0;
    uint32_t tileSpan_ = 0;
    float slope_ = 0.0f;
};

}  // namespace WqActImpl
#endif  // LEAKYRELU_WQ_IMPL_H
