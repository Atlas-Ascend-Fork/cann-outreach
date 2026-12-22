/*!
 * \file gelu.h
 * \brief Gelu 算子 kernel 类定义
 *
 * 公式：y = 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
 *
 * 用恒等式 1 + tanh(u) = 2 / (1 + exp(-2u)) 化简：
 *   y = x / (1 + exp(-2k * (x + 0.044715 * x^3)))，k = sqrt(2/pi)
 * 把系数并进去：-2k * (x + c2*x^3) = x * (a + b*x^2)
 *   a = -2k = -1.5957691216057308
 *   b = -2k*c2 = -0.07135481627260026
 * fp32 只要 7 条向量指令：
 *   t = x*x -> t = b*t -> t = t+a -> v = x*t -> v = exp(v) -> v = v+1 -> y = x/v
 * 其中 v = -2u，最后 x/(1+exp(-2u)) 就是 gelu。
 * fp16 先 Cast 到 fp32 再算，最后 CAST_RINT 转回：
 * x^2 在 fp16 下 |x|>15 就上溢 65504，放 fp32 里算更稳。
 *
 * 16384 个元素按核切完单核一块就放得下，不走 TPipe/TQue + 双缓冲，
 * 在 UB 里静态排布、用硬事件同步，省掉队列管理开销。
 */

#ifndef GELU_H
#define GELU_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "gelu_tiling_data.h"
#include "gelu_tiling_key.h"

namespace NsGelu {

using namespace AscendC;

constexpr int64_t ALIGN_BYTES = 32;
constexpr float GELU_A = -1.5957691216057308f;   // -2*sqrt(2/pi)
constexpr float GELU_B = -0.07135481627260026f;  // -2*sqrt(2/pi)*0.044715

constexpr event_t EV_MTE2_V = EVENT_ID0;
constexpr event_t EV_V_MTE3 = EVENT_ID1;
constexpr event_t EV_MTE3_V = EVENT_ID2;

template <typename T>
class Gelu {
public:
    __aicore__ inline Gelu() {}

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, const __gm__ GeluTilingData* tilingData)
    {
        const int64_t totalNum = tilingData->totalNum;
        const int64_t blockFactor = tilingData->blockFactor;
        const int64_t start = static_cast<int64_t>(GetBlockIdx()) * blockFactor;
        const int64_t remain = totalNum - start;
        blockLength_ = (remain <= 0) ? 0 : ((remain > blockFactor) ? blockFactor : remain);
        tileLength_ = tilingData->ubFactor;
        tileNum_ = (blockLength_ > 0 && tileLength_ > 0)
            ? (blockLength_ + tileLength_ - 1) / tileLength_ : 0;
        xGm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x) + start, blockLength_ > 0 ? blockLength_ : 0);
        yGm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(y) + start, blockLength_ > 0 ? blockLength_ : 0);
    }

    __aicore__ inline void Process()
    {
        if (blockLength_ <= 0 || tileNum_ <= 0) {
            return;
        }
        const uint32_t tileElems = static_cast<uint32_t>(tileLength_);
        const uint32_t tBytes = tileElems * static_cast<uint32_t>(sizeof(T));
        const uint32_t fBytes = tileElems * 4U;
        // UB 静态排布：x | y | xf | t | v（tileElems 按 32B 对齐，各块起址自然对齐）
        LocalTensor<T> xLocal(TPosition::VECIN, 0, tileElems);
        LocalTensor<T> yLocal(TPosition::VECOUT, tBytes, tileElems);
        LocalTensor<float> xf(TPosition::VECCALC, 2U * tBytes, tileElems);
        LocalTensor<float> t(TPosition::VECCALC, 2U * tBytes + fBytes, tileElems);
        LocalTensor<float> v(TPosition::VECCALC, 2U * tBytes + 2U * fBytes, tileElems);

        for (int64_t i = 0; i < tileNum_; ++i) {
            const int64_t offset = i * tileLength_;
            const int64_t remain = blockLength_ - offset;
            const uint32_t n = static_cast<uint32_t>(remain > tileLength_ ? tileLength_ : remain);

            CopyIn(xLocal, offset, n);
            SetFlag<HardEvent::MTE2_V>(EV_MTE2_V);
            WaitFlag<HardEvent::MTE2_V>(EV_MTE2_V);

            if (i > 0) {
                WaitFlag<HardEvent::MTE3_V>(EV_MTE3_V);  // 上一块 yLocal 写回完成才能覆盖
            }
            Compute(xLocal, yLocal, xf, t, v, n);

            SetFlag<HardEvent::V_MTE3>(EV_V_MTE3);
            WaitFlag<HardEvent::V_MTE3>(EV_V_MTE3);
            CopyOut(yLocal, offset, n);
            if (i + 1 < tileNum_) {
                SetFlag<HardEvent::MTE3_V>(EV_MTE3_V);
            }
        }
    }

private:
    __aicore__ inline void Compute(const LocalTensor<T>& xLocal, const LocalTensor<T>& yLocal,
        const LocalTensor<float>& xf, const LocalTensor<float>& t, const LocalTensor<float>& v, uint32_t n)
    {
        if constexpr (sizeof(T) == sizeof(float)) {
            Mul(t, xLocal, xLocal, n);   // x^2
            Muls(t, t, GELU_B, n);       // b*x^2
            Adds(t, t, GELU_A, n);       // a + b*x^2
            Mul(v, xLocal, t, n);        // v = -2u
            Exp(v, v, n);                // e^(-2u)
            Adds(v, v, 1.0f, n);         // 1 + e^(-2u)
            Div(yLocal, xLocal, v, n);   // y = x / (1 + e^(-2u))
        } else {
            Cast(xf, xLocal, RoundMode::CAST_NONE, n);
            Mul(t, xf, xf, n);
            Muls(t, t, GELU_B, n);
            Adds(t, t, GELU_A, n);
            Mul(v, xf, t, n);
            Exp(v, v, n);
            Adds(v, v, 1.0f, n);
            Div(t, xf, v, n);            // t 已用完，借来放商，避免原地覆盖输入
            Cast(yLocal, t, RoundMode::CAST_RINT, n);
        }
    }

    __aicore__ inline void CopyIn(const LocalTensor<T>& xLocal, int64_t offset, uint32_t n)
    {
        if ((n * static_cast<uint32_t>(sizeof(T)) & 31U) == 0U) {
            DataCopy(xLocal, xGm[offset], n);
        } else {
            DataCopyExtParams copyParams{1, static_cast<uint32_t>(n * sizeof(T)), 0, 0, 0};
            DataCopyPadExtParams<T> padParams{false, 0, 0, 0};
            DataCopyPad(xLocal, xGm[offset], copyParams, padParams);
        }
    }

    __aicore__ inline void CopyOut(const LocalTensor<T>& yLocal, int64_t offset, uint32_t n)
    {
        if ((n * static_cast<uint32_t>(sizeof(T)) & 31U) == 0U) {
            DataCopy(yGm[offset], yLocal, n);
        } else {
            DataCopyExtParams copyParams{1, static_cast<uint32_t>(n * sizeof(T)), 0, 0, 0};
            DataCopyPad(yGm[offset], yLocal, copyParams);
        }
    }

private:
    GlobalTensor<T> xGm;
    GlobalTensor<T> yGm;
    int64_t blockLength_ = 0;
    int64_t tileLength_ = 0;
    int64_t tileNum_ = 0;
};

} // namespace NsGelu
#endif // GELU_H