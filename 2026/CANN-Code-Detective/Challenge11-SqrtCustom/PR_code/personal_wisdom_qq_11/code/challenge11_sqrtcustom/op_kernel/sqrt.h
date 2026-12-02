/*!
 * \file sqrt.h
 * \brief Sqrt kernel 执行器（wisdom_qq 独立实现）
 *
 * 调度模型：host 侧把张量按 coreSpan 切成连续窗口，一核一窗；
 * 核内按 tileSpan 分批做 UB 往返（双缓冲），末批不足一个 tile 时
 * 走 DataCopyPad 精确搬运。计算仅依赖内建 Sqrt 指令。
 */

#ifndef SQRT_WQ_IMPL_H
#define SQRT_WQ_IMPL_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "sqrt_tiling_data.h"
#include "sqrt_tiling_key.h"

namespace WqSqrtImpl {

using namespace AscendC;

/* 双缓冲深度：入队/出队各两块，凑满一次流水线重叠 */
constexpr uint32_t PIPELINE_DEPTH = 2;

template <typename T>
class SqrtExecutor {
public:
    __aicore__ inline SqrtExecutor() {}

    /* 读取 tiling、按核号圈定本核窗口并完成 UB 内存规划 */
    __aicore__ inline void Begin(GM_ADDR x, GM_ADDR y, const SqrtTilingData* td)
    {
        const int64_t rank = static_cast<int64_t>(GetBlockIdx());
        winStart_ = rank * static_cast<int64_t>(td->coreSpan);
        winLen_ = 0;
        if (winStart_ < static_cast<int64_t>(td->numElems)) {
            int64_t left = static_cast<int64_t>(td->numElems) - winStart_;
            winLen_ = left < static_cast<int64_t>(td->coreSpan) ? left : static_cast<int64_t>(td->coreSpan);
        }
        tileSpan_ = td->tileSpan;

        /* 全量映射 GM，窗口内用 [winStart_ + off] 寻址 */
        gmIn_.SetGlobalBuffer((__gm__ T*)x, static_cast<int64_t>(td->numElems));
        gmOut_.SetGlobalBuffer((__gm__ T*)y, static_cast<int64_t>(td->numElems));

        pipe_.InitBuffer(queueIn_, PIPELINE_DEPTH, static_cast<uint32_t>(tileSpan_) * sizeof(T));
        pipe_.InitBuffer(queueOut_, PIPELINE_DEPTH, static_cast<uint32_t>(tileSpan_) * sizeof(T));
    }

    /* 主循环：按 tileSpan 步进，末批按真实剩余量处理 */
    __aicore__ inline void Run()
    {
        if (winLen_ <= 0 || tileSpan_ <= 0) {
            return;  /* 空张量或超出核数范围的本核直接空转 */
        }
        for (int64_t off = 0; off < winLen_; off += tileSpan_) {
            int64_t left = winLen_ - off;
            uint32_t cnt = left < static_cast<int64_t>(tileSpan_) ? static_cast<uint32_t>(left) : tileSpan_;
            Pull(winStart_ + off, cnt);
            SquareRoot(cnt);
            Push(winStart_ + off, cnt);
        }
    }

private:
    /* 32B 对齐契约：整 tile（必然是粒度整数倍）走对齐 DataCopy，否则走 DataCopyPad */
    __aicore__ inline bool WholeTile(uint32_t cnt) const
    {
        return cnt == tileSpan_;
    }

    __aicore__ inline void Pull(int64_t gmOff, uint32_t cnt)
    {
        LocalTensor<T> lx = queueIn_.template AllocTensor<T>();
        if (WholeTile(cnt)) {
            DataCopy(lx, gmIn_[gmOff], cnt);
        } else {
            DataCopyExtParams edge;
            edge.blockCount = 1;
            edge.blockLen = cnt * static_cast<uint32_t>(sizeof(T));
            edge.srcStride = 0;
            edge.dstStride = 0;
            DataCopyPadExtParams<T> fill;
            fill.isPad = false;       /* CANN 9.0.0 无 padValue 成员，且非补齐模式无需填充值 */
            fill.rightPadding = 0;
            fill.leftPadding = 0;
            DataCopyPad(lx, gmIn_[gmOff], edge, fill);
        }
        queueIn_.template EnQue<T>(lx);
    }

    __aicore__ inline void SquareRoot(uint32_t cnt)
    {
        LocalTensor<T> lx = queueIn_.template DeQue<T>();
        LocalTensor<T> ly = queueOut_.template AllocTensor<T>();
        /* y[i] = sqrt(x[i])，逐元素开方 */
        Sqrt<T>(ly, lx, cnt);
        queueOut_.template EnQue<T>(ly);
        queueIn_.template FreeTensor<T>(lx);
    }

    __aicore__ inline void Push(int64_t gmOff, uint32_t cnt)
    {
        LocalTensor<T> ly = queueOut_.template DeQue<T>();
        if (WholeTile(cnt)) {
            DataCopy(gmOut_[gmOff], ly, cnt);
        } else {
            /* 末批只回写 cnt 个元素，绝不触碰相邻张量的存储 */
            DataCopyExtParams edge;
            edge.blockCount = 1;
            edge.blockLen = cnt * static_cast<uint32_t>(sizeof(T));
            edge.srcStride = 0;
            edge.dstStride = 0;
            DataCopyPad(gmOut_[gmOff], ly, edge);
        }
        queueOut_.template FreeTensor<T>(ly);
    }

private:
    TPipe pipe_;
    TQue<QuePosition::VECIN, PIPELINE_DEPTH> queueIn_;
    TQue<QuePosition::VECOUT, PIPELINE_DEPTH> queueOut_;
    GlobalTensor<T> gmIn_;
    GlobalTensor<T> gmOut_;
    int64_t winStart_ = 0;
    int64_t winLen_ = 0;
    uint32_t tileSpan_ = 0;
};

}  // namespace WqSqrtImpl
#endif  // SQRT_WQ_IMPL_H
