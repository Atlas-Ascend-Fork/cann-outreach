/*!
 * \file less_equal.h
 * \brief LessEqual kernel（skytosky 独立实现，差异化技术路线）
 *
 * 计算 y = (x1 <= x2)，逐元素比较，输出 bool（1 字节/元素）。
 *
 * 与 half 域标量 Select 路线不同，本实现采用：
 *   1) fp16 输入先 Cast 提升到 fp32，所有 dtype 统一在 **float 域比较**，
 *      避免 fp16 比较的舍入语义差异（fp16 → fp32 为精确转换）；
 *   2) Compare(LE) 产位掩码 → Select(**VSEL_TENSOR_TENSOR_MODE**，
 *      one/zero 双张量) 在 float 域展开为 1.0f/0.0f；
 *   3) A2 上 Cast 不支持 float→uint8，故 **两级 Cast**：
 *      float→half(CAST_NONE) → uint8(CAST_RINT)。
 *
 * Compare/Select/Cast 的 count 按 256 元素对齐，每个向量 API 后显式
 * PipeBarrier<PIPE_V>() 消除掩码写读竞争；NaN 比较恒 false，
 * 与 torch.less_equal 语义一致。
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
constexpr int64_t CMP_ALIGN_ELEMS = 256;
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
        pipe_.InitBuffer(bufF1_, tileSpan_ * sizeof(float));
        pipe_.InitBuffer(bufF2_, tileSpan_ * sizeof(float));
        pipe_.InitBuffer(bufMask_, tileSpan_ * sizeof(uint8_t));
        pipe_.InitBuffer(bufOne_, tileSpan_ * sizeof(float));
        pipe_.InitBuffer(bufZero_, tileSpan_ * sizeof(float));
        pipe_.InitBuffer(bufHalf_, tileSpan_ * sizeof(half));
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
            padCfg.isPad = true;   /* CANN 9.0.0 无 padValue 成员 */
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
        LocalTensor<float> f1 = bufF1_.Get<float>();
        LocalTensor<float> f2 = bufF2_.Get<float>();
        LocalTensor<uint8_t> mask = bufMask_.Get<uint8_t>();
        LocalTensor<float> one = bufOne_.Get<float>();
        LocalTensor<float> zero = bufZero_.Get<float>();
        LocalTensor<float> selF = bufF1_.Get<float>();   /* 与 f1 复用：比较完成后源不再需要 */
        LocalTensor<half> selH = bufHalf_.Get<half>();

        uint32_t alignedNum = (cnt + static_cast<uint32_t>(CMP_ALIGN_ELEMS) - 1) /
                              static_cast<uint32_t>(CMP_ALIGN_ELEMS) *
                              static_cast<uint32_t>(CMP_ALIGN_ELEMS);

        LocalTensor<float> a = f1;
        LocalTensor<float> b = f2;
        if constexpr (sizeof(T) < sizeof(float)) {
            /* fp16 输入无损升精度后统一走 float 比较域 */
            Cast(f1, lx1, RoundMode::CAST_NONE, alignedNum);
            Cast(f2, lx2, RoundMode::CAST_NONE, alignedNum);
            PipeBarrier<PIPE_V>();
        } else {
            a = lx1;
            b = lx2;
        }

        /* 1) 位掩码：bit=1 表示 x1 <= x2 */
        Compare(mask, a, b, CMPMODE::LE, alignedNum);
        PipeBarrier<PIPE_V>();

        /* 2) 双张量 Select：bit=1 选 one，bit=0 选 zero */
        Duplicate(one, 1.0f, alignedNum);
        Duplicate(zero, 0.0f, alignedNum);
        PipeBarrier<PIPE_V>();
        Select(selF, mask, one, zero, SELMODE::VSEL_TENSOR_TENSOR_MODE, alignedNum);
        PipeBarrier<PIPE_V>();

        /* 3) 两级 Cast：float → half → uint8 */
        Cast(selH, selF, RoundMode::CAST_NONE, alignedNum);
        PipeBarrier<PIPE_V>();
        Cast(ly, selH, RoundMode::CAST_RINT, alignedNum);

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
    TBuf<QuePosition::VECCALC> bufF1_;
    TBuf<QuePosition::VECCALC> bufF2_;
    TBuf<QuePosition::VECCALC> bufMask_;
    TBuf<QuePosition::VECCALC> bufOne_;
    TBuf<QuePosition::VECCALC> bufZero_;
    TBuf<QuePosition::VECCALC> bufHalf_;
    GlobalTensor<T> gmX1_;
    GlobalTensor<T> gmX2_;
    GlobalTensor<uint8_t> gmY_;
    int64_t winBase_ = 0;
    int64_t winSize_ = 0;
    uint32_t tileSpan_ = 0;
};

} // namespace NsLessEqual
#endif // LESSEQUAL_H
