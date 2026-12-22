/*!
 * \file silu.h
 * \brief Silu 算子 kernel 类定义
 *
 * 公式：y = x * sigmoid(x) = x / (1 + exp(-x))
 *
 * 数据量只有 8*2048=16384 个元素，按核切完后单核一块就放得下，
 * 所以不走 TPipe/TQue + 双缓冲，直接在 UB 里静态排布、用硬事件同步，
 * 省掉框架的队列管理开销。fp16 先 Cast 成 fp32 算，再 CAST_RINT 转回。
 */

#ifndef SILU_H
#define SILU_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "silu_tiling_data.h"
#include "silu_tiling_key.h"

namespace NsSilu {

using namespace AscendC;

constexpr int64_t ALIGN_BYTES = 32;
constexpr event_t EV_MTE2_V = EVENT_ID0;
constexpr event_t EV_V_MTE3 = EVENT_ID1;

template <typename T>
class Silu {
public:
    __aicore__ inline Silu() {}

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, const __gm__ SiluTilingData* tilingData, int64_t totalNum)
    {
        const int64_t start = static_cast<int64_t>(AscendC::GetBlockIdx()) * tilingData->blockFactor;
        const int64_t remain = totalNum - start;
        this->blockLength = (remain <= 0) ? 0 : ((remain > tilingData->blockFactor) ? tilingData->blockFactor : remain);
        xGm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x) + start, this->blockLength);
        yGm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(y) + start, this->blockLength);
    }

    __aicore__ inline void Process()
    {
        if (this->blockLength <= 0) {
            return;
        }
        const int64_t count = this->blockLength;
        const uint32_t n = static_cast<uint32_t>(count);
        const int64_t tBytes = count * static_cast<int64_t>(sizeof(T));
        const int64_t fBytes = count * 4; // fp32 scratch 每块字节数

        // UB 静态排布：x | y | scratch1 | scratch2 | scratch3
        LocalTensor<T> xLocal(TPosition::VECIN, 0, static_cast<uint32_t>(count));
        LocalTensor<T> yLocal(TPosition::VECOUT, static_cast<uint32_t>(tBytes), static_cast<uint32_t>(count));
        LocalTensor<float> f1(TPosition::VECCALC, static_cast<uint32_t>(2 * tBytes), static_cast<uint32_t>(count));
        LocalTensor<float> f2(TPosition::VECCALC, static_cast<uint32_t>(2 * tBytes + fBytes), static_cast<uint32_t>(count));
        LocalTensor<float> f3(TPosition::VECCALC, static_cast<uint32_t>(2 * tBytes + 2 * fBytes), static_cast<uint32_t>(count));

        DataCopy(xLocal, xGm, n);
        SetFlag<HardEvent::MTE2_V>(EV_MTE2_V);
        WaitFlag<HardEvent::MTE2_V>(EV_MTE2_V);

        if constexpr (sizeof(T) == sizeof(half)) {
            // fp16：升 fp32 算，避免半精度 exp/div 的累积误差
            Cast(f1, xLocal, RoundMode::CAST_NONE, n);
            Muls(f2, f1, -1.0f, n);
            Exp(f2, f2, n);
            Adds(f2, f2, 1.0f, n);
            Div(f3, f1, f2, n);
            Cast(yLocal, f3, RoundMode::CAST_RINT, n);
        } else {
            Muls(f2, xLocal, -1.0f, n);
            Exp(f2, f2, n);
            Adds(f2, f2, 1.0f, n);
            Div(yLocal, xLocal, f2, n);
        }

        SetFlag<HardEvent::V_MTE3>(EV_V_MTE3);
        WaitFlag<HardEvent::V_MTE3>(EV_V_MTE3);
        DataCopy(yGm, yLocal, n);
    }

private:
    GlobalTensor<T> xGm;
    GlobalTensor<T> yGm;
    int64_t blockLength = 0;
};

} // namespace NsSilu
#endif // SILU_H
