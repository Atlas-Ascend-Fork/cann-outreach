#pragma once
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
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, const GeluTilingData* data)
    {
        const uint64_t total = data->totalNum;
        const uint64_t blockLength = data->blockFactor;
        const uint64_t base = GetBlockIdx() * blockLength;
        if (base >= total) {
            return;
        }
        length = total - base < blockLength ? total - base : blockLength;
        tileLength = data->ubFactor > 512 ? 512 : data->ubFactor;
        xGm.SetGlobalBuffer((__gm__ DT_X*)x + base, length);
        yGm.SetGlobalBuffer((__gm__ DT_X*)y + base, length);
        pipe.InitBuffer(inQueue, BUFFER_NUM, tileLength * sizeof(DT_X));
        pipe.InitBuffer(outQueue, BUFFER_NUM, tileLength * sizeof(DT_X));
        // FP16 输入在工作区末段转成 FP32，FP32 输入直接使用队列中的原值。
        pipe.InitBuffer(work, tileLength * sizeof(float) * (sizeof(DT_X) == 2 ? 3 : 2));
        pipe.InitBuffer(constants, tileLength * sizeof(float));
    }

    __aicore__ inline void Process()
    {
        for (uint32_t offset = 0; offset < length; offset += tileLength) {
            const uint32_t n = length - offset < tileLength ? length - offset : tileLength;
            CopyIn(offset, n);
            Compute(n);
            CopyOut(offset, n);
        }
    }

private:
    __aicore__ inline void CopyIn(uint32_t offset, uint32_t n)
    {
        auto x = inQueue.AllocTensor<DT_X>();
        if (n == tileLength) {
            DataCopy(x, xGm[offset], n);
        } else {
            DataCopyExtParams spec{1, static_cast<uint32_t>(n * sizeof(DT_X)), 0, 0, 0};
            DataCopyPad(x, xGm[offset], spec, DataCopyPadExtParams<DT_X>{false, 0, 0, 0});
        }
        inQueue.EnQue(x);
    }

    __aicore__ inline void Compute(uint32_t n)
    {
        auto input = inQueue.DeQue<DT_X>();
        auto output = outQueue.AllocTensor<DT_X>();
        auto poly = work.Get<float>();
        auto gate = poly[tileLength];
        auto c = constants.Get<float>();
        LocalTensor<float> x;
        if constexpr (sizeof(DT_X) == 2) {
            x = poly[2 * tileLength];
            Cast(x, input, RoundMode::CAST_NONE, n);
        } else {
            x = input;
        }

        constexpr float cubic = 0.044715f;
        constexpr float scale = 0.7978845608f;
        Mul(poly, x, x, n);
        Mul(poly, poly, x, n);
        Duplicate(c, cubic, n);
        Mul(poly, poly, c, n);
        Add(poly, x, poly, n);
        Duplicate(c, scale, n);
        Mul(poly, poly, c, n);
        // Tanh 的源和目的地址不能重叠。四个常量按使用顺序复用同一块 UB。
        AscendC::Tanh(gate, poly, n);
        Duplicate(c, 1.0f, n);
        Add(gate, gate, c, n);
        Duplicate(c, 0.5f, n);
        Mul(gate, gate, c, n);
        if constexpr (sizeof(DT_X) == 2) {
            Mul(gate, gate, x, n);
            Cast(output, gate, RoundMode::CAST_RINT, n);
        } else {
            Mul(output, gate, x, n);
        }
        outQueue.EnQue(output);
        inQueue.FreeTensor(input);
    }

    __aicore__ inline void CopyOut(uint32_t offset, uint32_t n)
    {
        auto y = outQueue.DeQue<DT_X>();
        if (n == tileLength) {
            DataCopy(yGm[offset], y, n);
        } else {
            DataCopyExtParams spec{1, static_cast<uint32_t>(n * sizeof(DT_X)), 0, 0, 0};
            DataCopyPad(yGm[offset], y, spec);
        }
        outQueue.FreeTensor(y);
    }

    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> inQueue;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outQueue;
    TBuf<QuePosition::VECCALC> work;
    TBuf<QuePosition::VECCALC> constants;
    GlobalTensor<DT_X> xGm, yGm;
    uint32_t length = 0;
    uint32_t tileLength = 0;
};
} // namespace NsGelu
