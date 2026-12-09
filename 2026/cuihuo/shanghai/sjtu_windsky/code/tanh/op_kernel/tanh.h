/*!
 * \file tanh.h
 * \brief Tanh 算子 kernel 类定义
 */

#ifndef TANH_H
#define TANH_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "tanh_tiling_data.h"
#include "tanh_tiling_key.h"

namespace NsTanh {

using namespace AscendC;

constexpr int32_t BUFFER_NUM = TANH_QUEUE_DEPTH;

template <typename T>
class Tanh {
public:
    __aicore__ inline Tanh(){};

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, const TanhTilingData* tilingData);
    __aicore__ inline void Process();

private:
    __aicore__ inline void CopyIn(int64_t progress, int64_t currentNum);
    __aicore__ inline void CopyOut(int64_t progress, int64_t currentNum);
    __aicore__ inline void Compute(int64_t currentNum);

private:
    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueueX;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outputQueueY;

    TBuf<QuePosition::VECCALC> scratch;
    GlobalTensor<T> inputGMX;
    GlobalTensor<T> outputGMY;

    int64_t blockLength_ = 0;
    int64_t ubLength_ = 0;
};

template <typename T>
__aicore__ inline void Tanh<T>::Init(GM_ADDR x, GM_ADDR y, const TanhTilingData* tiling)
{
    const int64_t start = GetBlockIdx() * tiling->blockFactor;
    if (start >= tiling->totalNum) {
        return;
    }
    const int64_t remaining = tiling->totalNum - start;
    blockLength_ = remaining < tiling->blockFactor ? remaining : tiling->blockFactor;
    const int64_t limit = tiling->ubFactor < TANH_MAX_TILE ? tiling->ubFactor : TANH_MAX_TILE;
    const int64_t align = 32 / sizeof(T);
    ubLength_ = (limit + align - 1) / align * align;
    inputGMX.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x) + start, blockLength_);
    outputGMY.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(y) + start, blockLength_);
    pipe.InitBuffer(inputQueueX, BUFFER_NUM, ubLength_ * sizeof(T));
    pipe.InitBuffer(outputQueueY, BUFFER_NUM, ubLength_ * sizeof(T));
    pipe.InitBuffer(scratch, TANH_FLOAT_BUFFERS * ubLength_ * sizeof(float));
}

template <typename T>
__aicore__ inline void Tanh<T>::CopyIn(int64_t offset, int64_t count)
{
    auto local = inputQueueX.AllocTensor<T>();
    DataCopyExtParams move{1, static_cast<uint32_t>(count * sizeof(T)), 0, 0, 0};
    DataCopyPadExtParams<T> pad{false, 0, 0, 0};
    DataCopyPad(local, inputGMX[offset], move, pad);
    inputQueueX.EnQue(local);
}

template <typename T>
__aicore__ inline void Tanh<T>::Compute(int64_t count)
{
    const int32_t n = static_cast<int32_t>(count);
    auto input = inputQueueX.DeQue<T>();
    auto output = outputQueueY.AllocTensor<T>();
    auto h = scratch.Get<float>();
    auto z = h[ubLength_];
    auto p = h[2 * ubLength_];
    auto q = h[3 * ubLength_];
    if constexpr (sizeof(T) == sizeof(float)) {
        Mins(h, input, 10.0f, n);
    } else {
        Cast(h, input, RoundMode::CAST_NONE, n);
        Mins(h, h, 10.0f, n);
    }
    Maxs(h, h, -10.0f, n);
    Muls(h, h, 0.5f, n);
    Mul(z, h, h, n);

    // [7/6] Pade approximation at half the argument, evaluated in float32.
    Adds(p, z, 378.0f, n);
    Mul(p, p, z, n);
    Adds(p, p, 17325.0f, n);
    Mul(p, p, z, n);
    Adds(p, p, 135135.0f, n);
    Mul(p, p, h, n);
    Muls(q, z, 28.0f, n);
    Adds(q, q, 3150.0f, n);
    Mul(q, q, z, n);
    Adds(q, q, 62370.0f, n);
    Mul(q, q, z, n);
    Adds(q, q, 135135.0f, n);
    Div(h, p, q, n);

    // tanh(2h) = 2*tanh(h)/(1+tanh(h)^2).
    Mul(q, h, h, n);
    Adds(q, q, 1.0f, n);
    Muls(p, h, 2.0f, n);
    if constexpr (sizeof(T) == sizeof(float)) {
        Div(output, p, q, n);
    } else {
        Div(h, p, q, n);
        Cast(output, h, RoundMode::CAST_RINT, n);
    }
    inputQueueX.FreeTensor(input);
    outputQueueY.EnQue(output);
}

template <typename T>
__aicore__ inline void Tanh<T>::CopyOut(int64_t offset, int64_t count)
{
    auto local = outputQueueY.DeQue<T>();
    DataCopyExtParams move{1, static_cast<uint32_t>(count * sizeof(T)), 0, 0, 0};
    DataCopyPad(outputGMY[offset], local, move);
    outputQueueY.FreeTensor(local);
}

template <typename T>
__aicore__ inline void Tanh<T>::Process()
{
    for (int64_t offset = 0; offset < blockLength_; offset += ubLength_) {
        const int64_t remaining = blockLength_ - offset;
        const int64_t count = remaining < ubLength_ ? remaining : ubLength_;
        CopyIn(offset, count);
        Compute(count);
        CopyOut(offset, count);
    }
}

} // namespace NsTanh
#endif // TANH_H
