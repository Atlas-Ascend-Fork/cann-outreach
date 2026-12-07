/*!
 * \file logaddexp.h
 * \brief Logaddexp 算子 kernel 类定义
 *
 * z = log(exp(x) + exp(y)) 的数值稳定形式：
 *   m = max(x, y), d = min(x, y) - m = -|x - y|
 *   z = m + log(1 + exp(d)),  d in (-inf, 0] -> exp(d) in (0, 1]
 * 不会上溢；d < -88.7 时 exp(d) 下溢为 0，z = m，误差 < 1e-38。
 */

#ifndef LOGADDEXP_H
#define LOGADDEXP_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "logaddexp_tiling_data.h"
#include "logaddexp_tiling_key.h"

namespace NsLogaddexp {

using namespace AscendC;

constexpr int32_t BUFFER_NUM = 2;

// ln(1 + u) = u * q(u), u in [0, 1]
// q 为 5 次多项式（Chebyshev 节点最小二乘拟合），fp32 Horner 最大绝对误差 ~6.1e-6；
// 叠加 vexp 相对误差后仍 < 1e-5，远小于 1e-3 容差。
constexpr float POLY_C0 = 0.9999918341636658f;
constexpr float POLY_C1 = -0.4993726909160614f;
constexpr float POLY_C2 = 0.3252955675125122f;
constexpr float POLY_C3 = -0.2102944552898407f;
constexpr float POLY_C4 = 0.10150061547756195f;
constexpr float POLY_C5 = -0.023979710415005684f;

template <typename T, bool USE_POLY>
class Logaddexp {
public:
    __aicore__ inline Logaddexp() = default;

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, GM_ADDR z, const LogaddexpTilingData* tilingData)
    {
        totalNum_ = tilingData->totalNum;
        blockFactor_ = tilingData->blockFactor;
        ubFactor_ = tilingData->ubFactor;

        const int64_t blockIdx = static_cast<int64_t>(GetBlockIdx());
        const int64_t start = blockIdx * blockFactor_;
        const int64_t remain = totalNum_ - start;
        blockLength_ = remain <= 0 ? 0 : (remain < blockFactor_ ? remain : blockFactor_);
        if (blockLength_ <= 0) {
            return;
        }

        gx_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x) + start, static_cast<uint64_t>(blockLength_));
        gy_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(y) + start, static_cast<uint64_t>(blockLength_));
        gz_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(z) + start, static_cast<uint64_t>(blockLength_));

        const uint32_t bufferBytes = static_cast<uint32_t>(ubFactor_ * static_cast<int64_t>(sizeof(T)));
        pipe_.InitBuffer(inputQueueX_, BUFFER_NUM, bufferBytes);
        pipe_.InitBuffer(inputQueueY_, BUFFER_NUM, bufferBytes);
        pipe_.InitBuffer(outputQueueZ_, BUFFER_NUM, bufferBytes);
    }

    __aicore__ inline void Process()
    {
        if (blockLength_ <= 0) {
            return;
        }
        const int64_t tiles = (blockLength_ + ubFactor_ - 1) / ubFactor_;
        CopyIn(0);
        for (int64_t i = 0; i < tiles; ++i) {
            if (i + 1 < tiles) {
                CopyIn(i + 1);
            }
            Compute(TileLen(i));
            CopyOut(i);
        }
    }

private:
    __aicore__ inline int64_t TileLen(int64_t index) const
    {
        const int64_t offset = index * ubFactor_;
        const int64_t remain = blockLength_ - offset;
        return remain < ubFactor_ ? remain : ubFactor_;
    }

    __aicore__ inline void CopyIn(int64_t index)
    {
        const int64_t offset = index * ubFactor_;
        const int64_t len = TileLen(index);

        LocalTensor<T> x = inputQueueX_.AllocTensor<T>();
        LocalTensor<T> y = inputQueueY_.AllocTensor<T>();

        if ((len & 7) == 0) {
            DataCopy(x, gx_[static_cast<uint64_t>(offset)], static_cast<uint32_t>(len));
            DataCopy(y, gy_[static_cast<uint64_t>(offset)], static_cast<uint32_t>(len));
        } else {
            const DataCopyExtParams params{1, static_cast<uint32_t>(len * static_cast<int64_t>(sizeof(T))), 0, 0, 0};
            const DataCopyPadExtParams<T> padParams{false, 0, 0, 0};
            DataCopyPad(x, gx_[static_cast<uint64_t>(offset)], params, padParams);
            DataCopyPad(y, gy_[static_cast<uint64_t>(offset)], params, padParams);
        }

        inputQueueX_.EnQue(x);
        inputQueueY_.EnQue(y);
    }

    __aicore__ inline void Compute(int64_t len)
    {
        const int32_t n = static_cast<int32_t>(len);
        LocalTensor<T> x = inputQueueX_.DeQue<T>();
        LocalTensor<T> y = inputQueueY_.DeQue<T>();
        LocalTensor<T> z = outputQueueZ_.AllocTensor<T>();

        Max(z, x, y, n);
        Min(x, x, y, n);
        Sub(x, x, z, n);
        Exp(x, x, n);
        if constexpr (USE_POLY) {
            // y 的输入数据在 Sub 之后已作废，复用为多项式临时区
            Muls(y, x, POLY_C5, n);
            Adds(y, y, POLY_C4, n);
            Mul(y, y, x, n);
            Adds(y, y, POLY_C3, n);
            Mul(y, y, x, n);
            Adds(y, y, POLY_C2, n);
            Mul(y, y, x, n);
            Adds(y, y, POLY_C1, n);
            Mul(y, y, x, n);
            Adds(y, y, POLY_C0, n);
            Mul(x, x, y, n);  // p = u * q(u)
        } else {
            Adds(x, x, static_cast<T>(1), n);
            Ln(x, x, n);
        }
        Add(z, z, x, n);

        outputQueueZ_.EnQue(z);
        inputQueueX_.FreeTensor(x);
        inputQueueY_.FreeTensor(y);
    }

    __aicore__ inline void CopyOut(int64_t index)
    {
        const int64_t offset = index * ubFactor_;
        const int64_t len = TileLen(index);

        LocalTensor<T> z = outputQueueZ_.DeQue<T>();
        if ((len & 7) == 0) {
            DataCopy(gz_[static_cast<uint64_t>(offset)], z, static_cast<uint32_t>(len));
        } else {
            const DataCopyExtParams params{1, static_cast<uint32_t>(len * static_cast<int64_t>(sizeof(T))), 0, 0, 0};
            DataCopyPad(gz_[static_cast<uint64_t>(offset)], z, params);
        }
        outputQueueZ_.FreeTensor(z);
    }

private:
    TPipe pipe_;
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueueX_;
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueueY_;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outputQueueZ_;

    GlobalTensor<T> gx_;
    GlobalTensor<T> gy_;
    GlobalTensor<T> gz_;

    int64_t totalNum_ = 0;
    int64_t blockFactor_ = 0;
    int64_t ubFactor_ = 0;
    int64_t blockLength_ = 0;
};

} // namespace NsLogaddexp
#endif // LOGADDEXP_H
