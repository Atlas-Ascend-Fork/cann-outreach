/*!
 * \file less_equal.h
 * \brief LessEqual kernel 执行器（wisdom_qq 独立实现）
 *
 * 计算 y = (x1 <= x2)，逐元素比较，输出 bool（1 字节/元素）。
 *
 * 数据通路：Compare(LE) 产 uint8 位掩码（8 元素/字节）
 *   → Select(VSEL_TENSOR_SCALAR_MODE) 在 half 域展开为 1.0f/0.0f
 *     （A2 上 Select 仅支持 half/float；dst 与 src 无别名）
 *   → Cast(half→uint8, CAST_RINT) 得 0/1 字节（1.0/0.0 转换精确）。
 *   Compare/Select/Cast 的 count 按 256 元素对齐（多算部分不写出），
 *   每个向量 API 之后显式 PipeBarrier<PIPE_V> 保证掩码写读同步。
 *
 * 调度：host 按 blockFactor 切连续窗口（末核兜不完整粒度块），核内
 * 按 ubFactor 双缓冲分批；对齐段 DataCopy 快路径、未对齐段 DataCopyPad。
 * NaN 语义由 Compare 指令保证（NaN 参与比较恒为 false，与 torch.less_equal 一致）。
 */

#ifndef LESSEQUAL_H
#define LESSEQUAL_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "less_equal_tiling_data.h"
#include "less_equal_tiling_key.h"

namespace NsLessEqual {

using namespace AscendC;

constexpr int32_t BUFFER_NUM = 2;
/* Compare/Select/Cast 的 count 对齐粒度（256 元素） */
constexpr int64_t CMP_ALIGN_ELEMS = 256;
/* MTE 搬运 32B 对齐 */
constexpr int64_t COPY_ALIGN_BYTES = 32;

template <typename T>
class LessEqual {
public:
    __aicore__ inline LessEqual(){};

    __aicore__ inline void Init(GM_ADDR x1, GM_ADDR x2, GM_ADDR y, const LessEqualTilingData* tilingData)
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

        gmX1_.SetGlobalBuffer((__gm__ T*)x1, total);
        gmX2_.SetGlobalBuffer((__gm__ T*)x2, total);
        gmY_.SetGlobalBuffer((__gm__ uint8_t*)y, total);

        pipe_.InitBuffer(queueX1_, BUFFER_NUM, tileSpan_ * sizeof(T));
        pipe_.InitBuffer(queueX2_, BUFFER_NUM, tileSpan_ * sizeof(T));
        pipe_.InitBuffer(queueY_, BUFFER_NUM, tileSpan_ * sizeof(uint8_t));
        pipe_.InitBuffer(bufMask_, tileSpan_ * sizeof(uint8_t));
        pipe_.InitBuffer(bufTrue_, tileSpan_ * sizeof(half));
        pipe_.InitBuffer(bufResult_, tileSpan_ * sizeof(half));
    }

    __aicore__ inline void Process()
    {
        if (winSize_ <= 0 || tileSpan_ <= 0) {
            return; /* 空张量 / 冗余核 */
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
    __aicore__ inline void CopyIn(int64_t gmOff, uint32_t cnt)
    {
        LocalTensor<T> lx1 = queueX1_.template AllocTensor<T>();
        LocalTensor<T> lx2 = queueX2_.template AllocTensor<T>();
        bool aligned = (gmOff * static_cast<int64_t>(sizeof(T))) % COPY_ALIGN_BYTES == 0 &&
                       (cnt * static_cast<int64_t>(sizeof(T))) % COPY_ALIGN_BYTES == 0;
        if (aligned) {
            DataCopy(lx1, gmX1_[gmOff], cnt);
            DataCopy(lx2, gmX2_[gmOff], cnt);
        } else {
            DataCopyExtParams tail;
            tail.blockCount = 1;
            tail.blockLen = cnt * static_cast<uint32_t>(sizeof(T));
            tail.srcStride = 0;
            tail.dstStride = 0;
            DataCopyPadExtParams<T> padCfg;
            padCfg.isPad = true;   /* CANN 9.0.0 的 DataCopyPadExtParams 无 padValue 成员 */
            padCfg.leftPadding = 0;
            padCfg.rightPadding = 0;
            DataCopyPad(lx1, gmX1_[gmOff], tail, padCfg);
            DataCopyPad(lx2, gmX2_[gmOff], tail, padCfg);
        }
        queueX1_.template EnQue<T>(lx1);
        queueX2_.template EnQue<T>(lx2);
    }

    __aicore__ inline void Compute(uint32_t cnt)
    {
        LocalTensor<T> lx1 = queueX1_.template DeQue<T>();
        LocalTensor<T> lx2 = queueX2_.template DeQue<T>();
        LocalTensor<uint8_t> ly = queueY_.template AllocTensor<uint8_t>();
        LocalTensor<uint8_t> mask = bufMask_.Get<uint8_t>();
        LocalTensor<half> truth = bufTrue_.Get<half>();
        LocalTensor<half> sel = bufResult_.Get<half>();

        /* Compare/Select/Cast 的 count 按 256 元素对齐（多算部分不写出） */
        uint32_t alignedNum = (cnt + static_cast<uint32_t>(CMP_ALIGN_ELEMS) - 1) /
                              static_cast<uint32_t>(CMP_ALIGN_ELEMS) *
                              static_cast<uint32_t>(CMP_ALIGN_ELEMS);

        /* 1) mask = (x1 <= x2)，bit-packed（8 元素/字节） */
        Compare(mask, lx1, lx2, CMPMODE::LE, alignedNum);
        PipeBarrier<PIPE_V>();

        /* 2) half 域展开：mask 位为 1 → 1.0f，否则 0.0f（scalar 模式） */
        Duplicate(truth, static_cast<half>(1.0f), alignedNum);
        PipeBarrier<PIPE_V>();
        Select(sel, mask, truth, static_cast<half>(0.0f),
               SELMODE::VSEL_TENSOR_SCALAR_MODE, alignedNum);
        PipeBarrier<PIPE_V>();

        /* 3) 转 uint8 字节：1.0f→1, 0.0f→0（转换精确） */
        Cast(ly, sel, RoundMode::CAST_RINT, alignedNum);

        queueY_.template EnQue<uint8_t>(ly);
        queueX1_.template FreeTensor<T>(lx1);
        queueX2_.template FreeTensor<T>(lx2);
    }

    __aicore__ inline void CopyOut(int64_t gmOff, uint32_t cnt)
    {
        LocalTensor<uint8_t> ly = queueY_.template DeQue<uint8_t>();
        bool aligned = (gmOff % COPY_ALIGN_BYTES == 0) && (cnt % COPY_ALIGN_BYTES == 0);
        if (aligned) {
            DataCopy(gmY_[gmOff], ly, cnt);
        } else {
            DataCopyExtParams tail;
            tail.blockCount = 1;
            tail.blockLen = cnt;
            tail.srcStride = 0;
            tail.dstStride = 0;
            DataCopyPad(gmY_[gmOff], ly, tail);
        }
        queueY_.template FreeTensor<uint8_t>(ly);
    }

private:
    TPipe pipe_;
    TQue<QuePosition::VECIN, BUFFER_NUM> queueX1_;
    TQue<QuePosition::VECIN, BUFFER_NUM> queueX2_;
    TQue<QuePosition::VECOUT, BUFFER_NUM> queueY_;
    TBuf<QuePosition::VECCALC> bufMask_;
    TBuf<QuePosition::VECCALC> bufTrue_;
    TBuf<QuePosition::VECCALC> bufResult_;
    GlobalTensor<T> gmX1_;
    GlobalTensor<T> gmX2_;
    GlobalTensor<uint8_t> gmY_;
    int64_t winBase_ = 0;
    int64_t winSize_ = 0;
    uint32_t tileSpan_ = 0;
};

} // namespace NsLessEqual
#endif // LESSEQUAL_H
