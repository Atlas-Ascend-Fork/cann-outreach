/*!
 * \file abs.h
 * \brief Abs kernel 执行器（wisdom_qq 独立实现）
 *
 * 调度：host 按 coreSpan 把张量切成连续窗口（一核一窗，末核兜不完整
 * 粒度块），核内按 tileSpan 分批 UB 往返（双缓冲）。
 *
 * 计算路径：不直接调用内建 Abs 指令，而是用
 *   neg = -1 * x   （Muls 标量乘）
 *   y   = max(x, neg)   （Max 归约）
 * 两者复合得到绝对值，正负零与 NaN 语义与标准 abs 一致。
 */

#ifndef ABS_WQ_IMPL_H
#define ABS_WQ_IMPL_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "abs_tiling_data.h"
#include "abs_tiling_key.h"

namespace WqAbsImpl {

using namespace AscendC;

constexpr uint32_t PIPE_DEPTH = 2;

template <typename T>
class AbsExecutor {
public:
    __aicore__ inline AbsExecutor() {}

    __aicore__ inline void Begin(GM_ADDR x, GM_ADDR y, const AbsTilingData* td)
    {
        int64_t rank = static_cast<int64_t>(GetBlockIdx());
        winBase_ = rank * static_cast<int64_t>(td->coreSpan);
        winSize_ = 0;
        if (winBase_ < static_cast<int64_t>(td->numElems)) {
            int64_t rest = static_cast<int64_t>(td->numElems) - winBase_;
            winSize_ = rest < static_cast<int64_t>(td->coreSpan) ? rest : static_cast<int64_t>(td->coreSpan);
        }
        tileSpan_ = td->tileSpan;

        gmX_.SetGlobalBuffer((__gm__ T*)x, static_cast<int64_t>(td->numElems));
        gmY_.SetGlobalBuffer((__gm__ T*)y, static_cast<int64_t>(td->numElems));

        pipe_.InitBuffer(linkIn_, PIPE_DEPTH, tileSpan_ * sizeof(T));
        pipe_.InitBuffer(linkOut_, PIPE_DEPTH, tileSpan_ * sizeof(T));
        pipe_.InitBuffer(mirror_, tileSpan_ * sizeof(T));  /* 暂存 -x */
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
            Absolute(cnt);
            Commit(winBase_ + off, cnt);
        }
    }

private:
    __aicore__ inline bool AlignedBulk(uint32_t cnt) const
    {
        return cnt == tileSpan_;  /* tileSpan 恒为粒度整数倍 ⇒ 32B 对齐 */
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
            padCfg.isPad = false;  /* CANN 9.0.0 的 PadExtParams 无 padValue 成员 */
            padCfg.rightPadding = 0;
            padCfg.leftPadding = 0;
            DataCopyPad(lx, gmX_[gmOff], tail, padCfg);
        }
        linkIn_.template EnQue<T>(lx);
    }

    __aicore__ inline void Absolute(uint32_t cnt)
    {
        LocalTensor<T> lx = linkIn_.template DeQue<T>();
        LocalTensor<T> ly = linkOut_.template AllocTensor<T>();
        LocalTensor<T> neg = mirror_.Get<T>();
        Muls<T>(neg, lx, -1.0f, cnt);   /* neg = -x */
        Max<T>(ly, lx, neg, cnt);       /* y = max(x, -x) = |x| */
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
            DataCopyPad(gmY_[gmOff], ly, tail);  /* 只回写有效字节 */
        }
        linkOut_.template FreeTensor<T>(ly);
    }

private:
    TPipe pipe_;
    TQue<QuePosition::VECIN, PIPE_DEPTH> linkIn_;
    TQue<QuePosition::VECOUT, PIPE_DEPTH> linkOut_;
    TBuf<QuePosition::VECCALC> mirror_;
    GlobalTensor<T> gmX_;
    GlobalTensor<T> gmY_;
    int64_t winBase_ = 0;
    int64_t winSize_ = 0;
    uint32_t tileSpan_ = 0;
};

}  // namespace WqAbsImpl
#endif  // ABS_WQ_IMPL_H
