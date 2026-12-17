/*!
 * \file less_equal.h
 * \brief LessEqual 算子 kernel 类定义
 *
 * y = (x1 <= x2)，输出 bool（uint8，1 字节/元素）。
 * 数据通路：Compare(LE) 生成位掩码 -> Duplicate 造 1/0 -> Select 按掩码选择
 *          -> Cast(half -> uint8) 写出 bool。
 */

#ifndef LESS_EQUAL_H
#define LESS_EQUAL_H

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
    __aicore__ inline LessEqual() {}

    __aicore__ inline void Init(GM_ADDR x1, GM_ADDR x2, GM_ADDR y, const LessEqualTilingData* tilingData)
    {
        total_ = tilingData->totalNum;
        perCore_ = tilingData->blockFactor;
        tile_ = tilingData->ubFactor;

        int64_t rank = static_cast<int64_t>(GetBlockIdx());
        begin_ = rank * perCore_;
        count_ = 0;
        if (begin_ < total_) {
            int64_t rest = total_ - begin_;
            count_ = rest < perCore_ ? rest : perCore_;
        }

        gmX1_.SetGlobalBuffer((__gm__ T*)x1, total_);
        gmX2_.SetGlobalBuffer((__gm__ T*)x2, total_);
        gmY_.SetGlobalBuffer((__gm__ uint8_t*)y, total_);

        pipe_.InitBuffer(qX1_, BUFFER_NUM, tile_ * sizeof(T));
        pipe_.InitBuffer(qX2_, BUFFER_NUM, tile_ * sizeof(T));
        pipe_.InitBuffer(qY_, BUFFER_NUM, tile_ * sizeof(uint8_t));
        pipe_.InitBuffer(bufA_, tile_ * sizeof(float));
        pipe_.InitBuffer(bufB_, tile_ * sizeof(float));
        pipe_.InitBuffer(bufMask_, tile_ * sizeof(uint8_t));
        pipe_.InitBuffer(bufOne_, tile_ * sizeof(float));
        pipe_.InitBuffer(bufZero_, tile_ * sizeof(float));
        pipe_.InitBuffer(bufHalf_, tile_ * sizeof(half));
    }

    __aicore__ inline void Process()
    {
        if (count_ <= 0 || tile_ <= 0) {
            return;
        }
        for (int64_t off = 0; off < count_; off += tile_) {
            uint32_t n = static_cast<uint32_t>(count_ - off);
            if (n > static_cast<uint32_t>(tile_)) {
                n = static_cast<uint32_t>(tile_);
            }
            CopyIn(begin_ + off, n);
            Compute(n);
            CopyOut(begin_ + off, n);
        }
    }

private:
    __aicore__ inline void CopyIn(int64_t gmOff, uint32_t n)
    {
        LocalTensor<T> lx1 = qX1_.template AllocTensor<T>();
        LocalTensor<T> lx2 = qX2_.template AllocTensor<T>();
        bool aligned = (gmOff * static_cast<int64_t>(sizeof(T))) % COPY_ALIGN_BYTES == 0 &&
                       (n * static_cast<int64_t>(sizeof(T))) % COPY_ALIGN_BYTES == 0;
        if (aligned) {
            DataCopy(lx1, gmX1_[gmOff], n);
            DataCopy(lx2, gmX2_[gmOff], n);
        } else {
            DataCopyExtParams params{1, static_cast<uint32_t>(n * sizeof(T)), 0, 0, 0};
            DataCopyPadExtParams<T> pad{false, 0, 0, static_cast<T>(0)};
            DataCopyPad(lx1, gmX1_[gmOff], params, pad);
            DataCopyPad(lx2, gmX2_[gmOff], params, pad);
        }
        qX1_.template EnQue<T>(lx1);
        qX2_.template EnQue<T>(lx2);
    }

    __aicore__ inline void Compute(uint32_t n)
    {
        LocalTensor<T> lx1 = qX1_.template DeQue<T>();
        LocalTensor<T> lx2 = qX2_.template DeQue<T>();
        LocalTensor<uint8_t> ly = qY_.template AllocTensor<uint8_t>();
        LocalTensor<float> fa = bufA_.Get<float>();
        LocalTensor<float> fb = bufB_.Get<float>();
        LocalTensor<uint8_t> mask = bufMask_.Get<uint8_t>();
        LocalTensor<float> one = bufOne_.Get<float>();
        LocalTensor<float> zero = bufZero_.Get<float>();
        LocalTensor<half> selH = bufHalf_.Get<half>();

        uint32_t cnt = (n + CMP_ALIGN_ELEMS - 1) / CMP_ALIGN_ELEMS * CMP_ALIGN_ELEMS;

        if constexpr (sizeof(T) == sizeof(float)) {
            Compare(mask, lx1, lx2, CMPMODE::LE, cnt);
        } else {
            Cast(fa, lx1, RoundMode::CAST_NONE, cnt);
            Cast(fb, lx2, RoundMode::CAST_NONE, cnt);
            PipeBarrier<PIPE_V>();
            Compare(mask, fa, fb, CMPMODE::LE, cnt);
        }
        PipeBarrier<PIPE_V>();

        Duplicate(one, 1.0f, cnt);
        Duplicate(zero, 0.0f, cnt);
        PipeBarrier<PIPE_V>();
        Select(fa, mask, one, zero, SELMODE::VSEL_TENSOR_TENSOR_MODE, cnt);
        PipeBarrier<PIPE_V>();

        Cast(selH, fa, RoundMode::CAST_NONE, cnt);
        PipeBarrier<PIPE_V>();
        Cast(ly, selH, RoundMode::CAST_RINT, cnt);

        qY_.template EnQue<uint8_t>(ly);
        qX1_.template FreeTensor<T>(lx1);
        qX2_.template FreeTensor<T>(lx2);
    }

    __aicore__ inline void CopyOut(int64_t gmOff, uint32_t n)
    {
        LocalTensor<uint8_t> ly = qY_.template DeQue<uint8_t>();
        if (gmOff % COPY_ALIGN_BYTES == 0 && n % COPY_ALIGN_BYTES == 0) {
            DataCopy(gmY_[gmOff], ly, n);
        } else {
            DataCopyExtParams params{1, n, 0, 0, 0};
            DataCopyPad(gmY_[gmOff], ly, params);
        }
        qY_.template FreeTensor<uint8_t>(ly);
    }

private:
    TPipe pipe_;
    TQue<QuePosition::VECIN, BUFFER_NUM> qX1_;
    TQue<QuePosition::VECIN, BUFFER_NUM> qX2_;
    TQue<QuePosition::VECOUT, BUFFER_NUM> qY_;
    TBuf<QuePosition::VECCALC> bufA_;
    TBuf<QuePosition::VECCALC> bufB_;
    TBuf<QuePosition::VECCALC> bufMask_;
    TBuf<QuePosition::VECCALC> bufOne_;
    TBuf<QuePosition::VECCALC> bufZero_;
    TBuf<QuePosition::VECCALC> bufHalf_;
    GlobalTensor<T> gmX1_;
    GlobalTensor<T> gmX2_;
    GlobalTensor<uint8_t> gmY_;
    int64_t total_ = 0;
    int64_t perCore_ = 1;
    int64_t begin_ = 0;
    int64_t count_ = 0;
    int64_t tile_ = 0;
};

} // namespace NsLessEqual
#endif // LESS_EQUAL_H
