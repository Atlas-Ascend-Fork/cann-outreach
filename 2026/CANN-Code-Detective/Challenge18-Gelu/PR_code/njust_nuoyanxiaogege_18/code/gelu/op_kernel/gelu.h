/*!
 * \file gelu.h
 * \brief Gelu 算子 kernel 类定义
 */

#ifndef GELU_H
#define GELU_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "gelu_tiling_data.h"
#include "gelu_tiling_key.h"

namespace NsGelu {

using namespace AscendC;

constexpr int32_t BUFFER_NUM = 2;

template <typename DT_X>
class Gelu {
public:
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, const GeluTilingData* tilingData)
    {
        const int64_t span = tilingData->blockFactor;
        const int64_t tile = tilingData->ubFactor;
        const int64_t total = tilingData->totalNum;
        const int64_t core = GetBlockIdx();
        if (total <= 0 || span <= 0 || tile <= 0 || tile > 256 ||
            tile % (32 / sizeof(DT_X)) != 0 || core > (total - 1) / span) {
            return;
        }
        const int64_t offset = core * span;
        blockLength_ = total - offset < span ? total - offset : span;
        tileLength_ = static_cast<uint32_t>(tile);
        xGm_.SetGlobalBuffer(reinterpret_cast<__gm__ DT_X*>(x) + offset, blockLength_);
        yGm_.SetGlobalBuffer(reinterpret_cast<__gm__ DT_X*>(y) + offset, blockLength_);
        pipe_.InitBuffer(work_, tileLength_ * sizeof(float));
        if constexpr (sizeof(DT_X) == sizeof(half)) {
            pipe_.InitBuffer(promoted_, tileLength_ * sizeof(float));
        }
        pipe_.InitBuffer(input_, BUFFER_NUM, tileLength_ * sizeof(DT_X));
        pipe_.InitBuffer(output_, BUFFER_NUM, tileLength_ * sizeof(DT_X));
    }

    __aicore__ inline void Process()
    {
        int64_t offset = 0;
        while (offset < blockLength_) {
            const int64_t left = blockLength_ - offset;
            const uint32_t count = left < tileLength_ ? static_cast<uint32_t>(left) : tileLength_;
            CopyIn(offset, count);
            Compute(count);
            CopyOut(offset, count);
            offset += count;
        }
    }

private:
    __aicore__ inline void CopyIn(int64_t offset, uint32_t count)
    {
        auto x = input_.AllocTensor<DT_X>();
        if (count % (32 / sizeof(DT_X)) == 0) {
            DataCopy(x, xGm_[offset], count);
        } else {
            DataCopyExtParams copy{1, static_cast<uint32_t>(count * sizeof(DT_X)), 0, 0, 0};
            DataCopyPadExtParams<DT_X> pad{};
            DataCopyPad(x, xGm_[offset], copy, pad);
        }
        input_.EnQue(x);
    }

    // (1 + tanh(z)) / 2 = 1 / (1 + exp(-2z)).
    __aicore__ inline void Evaluate(LocalTensor<float> x, LocalTensor<float> y, uint32_t count)
    {
        constexpr float cubic = 0.044715f;
        constexpr float scale = -1.5957691216f; // -2 * sqrt(2/pi)
        auto tmp = work_.Get<float>();
        Mul(tmp, x, x, count);
        PipeBarrier<PIPE_V>();
        Muls(tmp, tmp, cubic, count);
        PipeBarrier<PIPE_V>();
        Adds(tmp, tmp, 1.0f, count);
        PipeBarrier<PIPE_V>();
        Mul(tmp, tmp, x, count);
        PipeBarrier<PIPE_V>();
        Muls(tmp, tmp, scale, count);
        PipeBarrier<PIPE_V>();
        Exp(tmp, tmp, count);
        PipeBarrier<PIPE_V>();
        Adds(tmp, tmp, 1.0f, count);
        PipeBarrier<PIPE_V>();
        Div(y, x, tmp, count);
        PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void Compute(uint32_t count)
    {
        auto x = input_.DeQue<DT_X>();
        auto y = output_.AllocTensor<DT_X>();
        if constexpr (sizeof(DT_X) == sizeof(half)) {
            auto fp = promoted_.Get<float>();
            Cast(fp, x, RoundMode::CAST_NONE, count);
            PipeBarrier<PIPE_V>();
            Evaluate(fp, fp, count);
            Cast(y, fp, RoundMode::CAST_RINT, count);
            PipeBarrier<PIPE_V>();
        } else {
            Evaluate(x, y, count);
        }
        output_.EnQue(y);
        input_.FreeTensor(x);
    }

    __aicore__ inline void CopyOut(int64_t offset, uint32_t count)
    {
        auto y = output_.DeQue<DT_X>();
        if (count % (32 / sizeof(DT_X)) == 0) {
            DataCopy(yGm_[offset], y, count);
        } else {
            DataCopyExtParams copy{1, static_cast<uint32_t>(count * sizeof(DT_X)), 0, 0, 0};
            DataCopyPad(yGm_[offset], y, copy);
        }
        output_.FreeTensor(y);
    }

    TPipe pipe_;
    TBuf<TPosition::VECCALC> work_;
    TBuf<TPosition::VECCALC> promoted_;
    TQue<TPosition::VECIN, BUFFER_NUM> input_;
    TQue<TPosition::VECOUT, BUFFER_NUM> output_;
    GlobalTensor<DT_X> xGm_;
    GlobalTensor<DT_X> yGm_;
    int64_t blockLength_ = 0;
    uint32_t tileLength_;
};

} // namespace NsGelu
#endif // GELU_H