/*!
 * \file addcmul.h
 * \brief Addcmul kernel 执行器（wisdom_qq 独立实现）
 *
 * 计算 y = input + value · x1 ⊙ x2（三输入同形同量，host 侧已校验）。
 *
 * 计算分解：
 *   prod = x1 ⊙ x2           —— Mul
 *   prod = value · prod      —— Muls（标量乘，value 来自 tilingData）
 *   y    = input + prod      —— Add
 *
 * 调度：host 按 coreSpan 切连续窗口（末核兜不完整粒度块），核内
 * 按 tileSpan 双缓冲分批；整 tile 对齐 DataCopy、末批 DataCopyPad。
 */

#ifndef ADDCMUL_WQ_IMPL_H
#define ADDCMUL_WQ_IMPL_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "addcmul_tiling_data.h"
#include "addcmul_tiling_key.h"

namespace WqFuseImpl {

using namespace AscendC;

constexpr uint32_t PIPE_DEPTH = 2;

template <typename T>
class AddcmulExecutor {
public:
    __aicore__ inline AddcmulExecutor() {}

    __aicore__ inline void Begin(GM_ADDR input, GM_ADDR x1, GM_ADDR x2, GM_ADDR y,
                                 const AddcmulTilingData* td)
    {
        int64_t rank = static_cast<int64_t>(GetBlockIdx());
        winBase_ = rank * static_cast<int64_t>(td->coreSpan);
        winSize_ = 0;
        if (winBase_ < static_cast<int64_t>(td->numElems)) {
            int64_t rest = static_cast<int64_t>(td->numElems) - winBase_;
            winSize_ = rest < static_cast<int64_t>(td->coreSpan) ? rest : static_cast<int64_t>(td->coreSpan);
        }
        tileSpan_ = td->tileSpan;
        scale_ = td->scale;

        /* 三输入一输出按同一窗口寻址（元素数一致由 tiling 校验保证） */
        gmIn_.SetGlobalBuffer((__gm__ T*)input, static_cast<int64_t>(td->numElems));
        gmA_.SetGlobalBuffer((__gm__ T*)x1, static_cast<int64_t>(td->numElems));
        gmB_.SetGlobalBuffer((__gm__ T*)x2, static_cast<int64_t>(td->numElems));
        gmY_.SetGlobalBuffer((__gm__ T*)y, static_cast<int64_t>(td->numElems));

        pipe_.InitBuffer(linkBase_, PIPE_DEPTH, tileSpan_ * sizeof(T));
        pipe_.InitBuffer(linkA_, PIPE_DEPTH, tileSpan_ * sizeof(T));
        pipe_.InitBuffer(linkB_, PIPE_DEPTH, tileSpan_ * sizeof(T));
        pipe_.InitBuffer(linkOut_, PIPE_DEPTH, tileSpan_ * sizeof(T));
        pipe_.InitBuffer(bufProd_, tileSpan_ * sizeof(T));  /* x1⊙x2 与缩放结果暂存 */
    }

    __aicore__ inline void Run()
    {
        if (winSize_ <= 0 || tileSpan_ <= 0) {
            return;  /* 空张量 / 冗余核 */
        }
        for (int64_t off = 0; off < winSize_; off += tileSpan_) {
            int64_t rest = winSize_ - off;
            uint32_t cnt = rest < static_cast<int64_t>(tileSpan_) ? static_cast<uint32_t>(rest) : tileSpan_;
            FetchAll(winBase_ + off, cnt);
            MultiplyAdd(cnt);
            Commit(winBase_ + off, cnt);
        }
    }

private:
    __aicore__ inline bool AlignedBulk(uint32_t cnt) const
    {
        return cnt == tileSpan_;
    }

    /* 单次入队三个输入 tile，Pad 路径参数完全一致 */
    __aicore__ inline void FetchAll(int64_t gmOff, uint32_t cnt)
    {
        LocalTensor<T> lb = linkBase_.template AllocTensor<T>();
        LocalTensor<T> la = linkA_.template AllocTensor<T>();
        LocalTensor<T> lbx2 = linkB_.template AllocTensor<T>();
        if (AlignedBulk(cnt)) {
            DataCopy(lb, gmIn_[gmOff], cnt);
            DataCopy(la, gmA_[gmOff], cnt);
            DataCopy(lbx2, gmB_[gmOff], cnt);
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
            DataCopyPad(lb, gmIn_[gmOff], tail, padCfg);
            DataCopyPad(la, gmA_[gmOff], tail, padCfg);
            DataCopyPad(lbx2, gmB_[gmOff], tail, padCfg);
        }
        linkBase_.template EnQue<T>(lb);
        linkA_.template EnQue<T>(la);
        linkB_.template EnQue<T>(lbx2);
    }

    __aicore__ inline void MultiplyAdd(uint32_t cnt)
    {
        LocalTensor<T> lb = linkBase_.template DeQue<T>();
        LocalTensor<T> la = linkA_.template DeQue<T>();
        LocalTensor<T> lbx2 = linkB_.template DeQue<T>();
        LocalTensor<T> ly = linkOut_.template AllocTensor<T>();
        LocalTensor<T> prod = bufProd_.Get<T>();

        Mul<T>(prod, la, lbx2, cnt);        /* prod = x1 ⊙ x2 */
        Muls<T>(prod, prod, scale_, cnt);   /* prod = value · prod */
        Add<T>(ly, lb, prod, cnt);          /* y = input + prod */

        linkOut_.template EnQue<T>(ly);
        linkBase_.template FreeTensor<T>(lb);
        linkA_.template FreeTensor<T>(la);
        linkB_.template FreeTensor<T>(lbx2);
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
    TQue<QuePosition::VECIN, PIPE_DEPTH> linkBase_;  /* input */
    TQue<QuePosition::VECIN, PIPE_DEPTH> linkA_;     /* x1 */
    TQue<QuePosition::VECIN, PIPE_DEPTH> linkB_;     /* x2 */
    TQue<QuePosition::VECOUT, PIPE_DEPTH> linkOut_;  /* y */
    TBuf<QuePosition::VECCALC> bufProd_;
    GlobalTensor<T> gmIn_;
    GlobalTensor<T> gmA_;
    GlobalTensor<T> gmB_;
    GlobalTensor<T> gmY_;
    int64_t winBase_ = 0;
    int64_t winSize_ = 0;
    uint32_t tileSpan_ = 0;
    float scale_ = 0.0f;
};

}  // namespace WqFuseImpl
#endif  // ADDCMUL_WQ_IMPL_H
