/*!
 * \file gelu.h
 * \brief Tanh approximation of Gelu for FP16 and FP32 tensors.
 */

#ifndef GELU_H
#define GELU_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "gelu_tiling_data.h"
#include "gelu_tiling_key.h"

namespace NsGelu {
using namespace AscendC;

constexpr float CUBIC_COEFF = 0.044715f;
constexpr float SQRT_TWO_OVER_PI = 0.7978845608028654f;

template <typename T>
class Gelu {
public:
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, const GeluTilingData* tiling)
    {
        if (tiling == nullptr || tiling->totalNum <= 0 || tiling->blockFactor <= 0 ||
            tiling->ubFactor <= 0 || tiling->ubFactor > MAX_TILE || tiling->ubFactor % TILE_ALIGNMENT != 0) {
            return;
        }
        const int64_t blockId = GetBlockIdx();
        if (blockId > (tiling->totalNum - 1) / tiling->blockFactor) {
            return;
        }
        const int64_t start = blockId * tiling->blockFactor;
        const int64_t remaining = tiling->totalNum - start;
        length_ = remaining < tiling->blockFactor ? remaining : tiling->blockFactor;
        tile_ = static_cast<uint32_t>(tiling->ubFactor);
        input_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x) + start, length_);
        output_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(y) + start, length_);

        constexpr uint32_t planes = WORK_PLANES + (sizeof(T) == sizeof(half) ? 1 : 0);
        pipe_.InitBuffer(inQueue_, BUFFER_NUM, tile_ * sizeof(T));
        pipe_.InitBuffer(outQueue_, BUFFER_NUM, tile_ * sizeof(T));
        pipe_.InitBuffer(work_, planes * tile_ * sizeof(float));
        pipe_.InitBuffer(shared_, TANH_PLANES * tile_ * sizeof(float));
    }

    __aicore__ inline void Process()
    {
        for (int64_t offset = 0; offset < length_;) {
            const int64_t remaining = length_ - offset;
            const uint32_t count = remaining < tile_ ? static_cast<uint32_t>(remaining) : tile_;
            CopyIn(offset, count);
            Compute(count);
            CopyOut(offset, count);
            offset += count;
        }
    }

private:
    __aicore__ inline void CopyIn(int64_t offset, uint32_t count)
    {
        auto x = inQueue_.template AllocTensor<T>();
        const DataCopyExtParams copy{1, static_cast<uint32_t>(count * sizeof(T)), 0, 0, 0};
        const DataCopyPadExtParams<T> pad{false, 0, 0, 0};
        DataCopyPad(x, input_[offset], copy, pad);
        inQueue_.EnQue(x);
    }

    __aicore__ inline void Compute(uint32_t count)
    {
        auto input = inQueue_.template DeQue<T>();
        auto output = outQueue_.template AllocTensor<T>();
        auto poly = work_.Get<float>();
        auto gate = poly[tile_];
        auto constant = shared_.Get<float>();
        LocalTensor<float> x;
        if constexpr (sizeof(T) == sizeof(half)) {
            x = poly[WORK_PLANES * tile_];
            Cast(x, input, RoundMode::CAST_NONE, count);
            PipeBarrier<PIPE_V>();
        } else {
            x = input;
        }

        // Keep x intact for the final product. Reuse the constant buffer as
        // Tanh scratch only after the polynomial has consumed its last scale.
        Mul(poly, x, x, count);
        Duplicate(constant, CUBIC_COEFF, count);
        PipeBarrier<PIPE_V>();
        Mul(poly, poly, x, count);
        PipeBarrier<PIPE_V>();
        Mul(poly, poly, constant, count);
        PipeBarrier<PIPE_V>();
        Add(poly, poly, x, count);
        Duplicate(constant, SQRT_TWO_OVER_PI, count);
        PipeBarrier<PIPE_V>();
        Mul(poly, poly, constant, count);
        PipeBarrier<PIPE_V>();
        AscendC::Tanh(gate, poly, shared_.Get<uint8_t>(), count);
        PipeBarrier<PIPE_V>();
        Duplicate(constant, 1.0f, count);
        PipeBarrier<PIPE_V>();
        Add(gate, gate, constant, count);
        PipeBarrier<PIPE_V>();
        Duplicate(constant, 0.5f, count);
        PipeBarrier<PIPE_V>();
        Mul(gate, gate, constant, count);
        PipeBarrier<PIPE_V>();
        if constexpr (sizeof(T) == sizeof(half)) {
            Mul(poly, x, gate, count);
            PipeBarrier<PIPE_V>();
            Cast(output, poly, RoundMode::CAST_RINT, count);
        } else {
            Mul(output, x, gate, count);
        }
        outQueue_.EnQue(output);
        inQueue_.FreeTensor(input);
    }

    __aicore__ inline void CopyOut(int64_t offset, uint32_t count)
    {
        auto y = outQueue_.template DeQue<T>();
        const DataCopyExtParams copy{1, static_cast<uint32_t>(count * sizeof(T)), 0, 0, 0};
        DataCopyPad(output_[offset], y, copy);
        outQueue_.FreeTensor(y);
    }

    TPipe pipe_;
    TQue<QuePosition::VECIN, BUFFER_NUM> inQueue_;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outQueue_;
    TBuf<QuePosition::VECCALC> work_;
    TBuf<QuePosition::VECCALC> shared_;
    GlobalTensor<T> input_;
    GlobalTensor<T> output_;
    int64_t length_ = 0;
    uint32_t tile_ = 0;
};
} // namespace NsGelu
#endif // GELU_H
