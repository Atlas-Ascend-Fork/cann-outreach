/*!
 * \file addcmul.h
 * \brief Addcmul 算子 kernel 类定义
 *
 * 计算公式：y = input + value * x1 * x2
 * 三输入 VECIN 队列，value 由 tilingData 下发，Duplicate + Mul + Mul + Add 复合计算。
 */

#ifndef ADDCMUL_H
#define ADDCMUL_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "addcmul_tiling_data.h"
#include "addcmul_tiling_key.h"

namespace NsAddcmul {

using namespace AscendC;

constexpr int32_t BUFFER_NUM = 1;
constexpr int64_t COPY_ALIGN_BYTES = 32;

template <typename T>
class Addcmul {
public:
    __aicore__ inline Addcmul() {}

    __aicore__ inline void Init(GM_ADDR input, GM_ADDR x1, GM_ADDR x2, GM_ADDR y,
                                const AddcmulTilingData* tilingData)
    {
        total_ = tilingData->totalNum;
        perCore_ = tilingData->blockFactor;
        tile_ = tilingData->ubFactor;
        value_ = tilingData->value;

        int64_t rank = static_cast<int64_t>(GetBlockIdx());
        begin_ = rank * perCore_;
        count_ = 0;
        if (begin_ < total_) {
            int64_t rest = total_ - begin_;
            count_ = rest < perCore_ ? rest : perCore_;
        }

        gmInput_.SetGlobalBuffer((__gm__ T*)input, total_);
        gmX1_.SetGlobalBuffer((__gm__ T*)x1, total_);
        gmX2_.SetGlobalBuffer((__gm__ T*)x2, total_);
        gmY_.SetGlobalBuffer((__gm__ T*)y, total_);

        pipe_.InitBuffer(qInput_, BUFFER_NUM, tile_ * sizeof(T));
        pipe_.InitBuffer(qX1_, BUFFER_NUM, tile_ * sizeof(T));
        pipe_.InitBuffer(qX2_, BUFFER_NUM, tile_ * sizeof(T));
        pipe_.InitBuffer(qY_, BUFFER_NUM, tile_ * sizeof(T));
        pipe_.InitBuffer(bufTmp_, tile_ * sizeof(T));
        pipe_.InitBuffer(bufVal_, tile_ * sizeof(T));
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
        LocalTensor<T> in = qInput_.template AllocTensor<T>();
        LocalTensor<T> a = qX1_.template AllocTensor<T>();
        LocalTensor<T> b = qX2_.template AllocTensor<T>();
        bool aligned = (gmOff * static_cast<int64_t>(sizeof(T))) % COPY_ALIGN_BYTES == 0 &&
                       (n * static_cast<int64_t>(sizeof(T))) % COPY_ALIGN_BYTES == 0;
        if (aligned) {
            DataCopy(in, gmInput_[gmOff], n);
            DataCopy(a, gmX1_[gmOff], n);
            DataCopy(b, gmX2_[gmOff], n);
        } else {
            DataCopyExtParams params{1, static_cast<uint32_t>(n * sizeof(T)), 0, 0, 0};
            DataCopyPadExtParams<T> pad{false, 0, 0, static_cast<T>(0)};
            DataCopyPad(in, gmInput_[gmOff], params, pad);
            DataCopyPad(a, gmX1_[gmOff], params, pad);
            DataCopyPad(b, gmX2_[gmOff], params, pad);
        }
        qInput_.template EnQue<T>(in);
        qX1_.template EnQue<T>(a);
        qX2_.template EnQue<T>(b);
    }

    __aicore__ inline void Compute(uint32_t n)
    {
        LocalTensor<T> in = qInput_.template DeQue<T>();
        LocalTensor<T> a = qX1_.template DeQue<T>();
        LocalTensor<T> b = qX2_.template DeQue<T>();
        LocalTensor<T> out = qY_.template AllocTensor<T>();
        LocalTensor<T> tmp = bufTmp_.Get<T>();
        LocalTensor<T> val = bufVal_.Get<T>();

        constexpr uint32_t ALIGN_ELEMS = COPY_ALIGN_BYTES / sizeof(T);
        uint32_t cnt = (n + ALIGN_ELEMS - 1U) / ALIGN_ELEMS * ALIGN_ELEMS;  // 32B 对齐
        Duplicate(val, static_cast<T>(value_), cnt);
        PipeBarrier<PIPE_V>();
        Mul(tmp, a, val, cnt);
        PipeBarrier<PIPE_V>();
        Mul(tmp, tmp, b, cnt);
        PipeBarrier<PIPE_V>();
        Add(out, in, tmp, cnt);

        qY_.template EnQue<T>(out);
        qInput_.template FreeTensor<T>(in);
        qX1_.template FreeTensor<T>(a);
        qX2_.template FreeTensor<T>(b);
    }

    __aicore__ inline void CopyOut(int64_t gmOff, uint32_t n)
    {
        LocalTensor<T> out = qY_.template DeQue<T>();
        if ((gmOff * static_cast<int64_t>(sizeof(T))) % COPY_ALIGN_BYTES == 0 &&
            (n * static_cast<int64_t>(sizeof(T))) % COPY_ALIGN_BYTES == 0) {
            DataCopy(gmY_[gmOff], out, n);
        } else {
            DataCopyExtParams params{1, static_cast<uint32_t>(n * sizeof(T)), 0, 0, 0};
            DataCopyPad(gmY_[gmOff], out, params);
        }
        qY_.template FreeTensor<T>(out);
    }

private:
    TPipe pipe_;
    TQue<QuePosition::VECIN, BUFFER_NUM> qInput_;
    TQue<QuePosition::VECIN, BUFFER_NUM> qX1_;
    TQue<QuePosition::VECIN, BUFFER_NUM> qX2_;
    TQue<QuePosition::VECOUT, BUFFER_NUM> qY_;
    TBuf<QuePosition::VECCALC> bufTmp_;
    TBuf<QuePosition::VECCALC> bufVal_;
    GlobalTensor<T> gmInput_;
    GlobalTensor<T> gmX1_;
    GlobalTensor<T> gmX2_;
    GlobalTensor<T> gmY_;
    int64_t total_ = 0;
    int64_t perCore_ = 1;
    int64_t begin_ = 0;
    int64_t count_ = 0;
    int64_t tile_ = 0;
    float value_ = 1.0f;
};

} // namespace NsAddcmul
#endif // ADDCMUL_H
