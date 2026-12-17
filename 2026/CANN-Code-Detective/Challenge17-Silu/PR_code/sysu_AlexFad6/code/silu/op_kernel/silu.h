/*!
 * \file silu.h
 * \brief Silu 算子 kernel 类定义（静态 UB 布局 + 手动 SetFlag/WaitFlag 同步）
 *
 * 计算公式：y = x * sigmoid(x) = x / (1 + exp(-x))
 *   - float32 路径：直接在 float 上计算（4 条向量指令，y 复用为中间结果）；
 *   - float16 路径：先 Cast 到 float 计算，再 Cast 回 half，避免 half 逐级舍入误差。
 */

#ifndef SILU_H
#define SILU_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "silu_tiling_data.h"
#include "silu_tiling_key.h"

namespace NsSilu {

using namespace AscendC;

template <typename T>
class Silu {
public:
    __aicore__ inline Silu(){};

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, const SiluTilingData* tilingData);
    __aicore__ inline void Process();

private:
    __aicore__ inline void CopyIn(int64_t gmOffset, int64_t currentNum);
    __aicore__ inline void Compute(int64_t currentNum);
    __aicore__ inline void CopyOut(int64_t gmOffset, int64_t currentNum);

private:
    static constexpr event_t EV_MTE2_V = EVENT_ID0;     // MTE2 -> V，输入就绪
    static constexpr event_t EV_V_MTE3 = EVENT_ID1;     // V -> MTE3，输出就绪
    static constexpr event_t EV_MTE3_MTE2 = EVENT_ID2;  // MTE3 -> MTE2，输入 buffer 可复用

    LocalTensor<T> xLocal_;
    LocalTensor<T> yLocal_;
    LocalTensor<float> fX_;
    LocalTensor<float> fT_;

    GlobalTensor<T> xGM_;
    GlobalTensor<T> yGM_;

    int64_t blockLength_ = 0;
    int64_t ubLength_ = 0;
    int64_t loopCount_ = 0;
};

template <typename T>
__aicore__ inline void Silu<T>::Init(GM_ADDR x, GM_ADDR y, const SiluTilingData* tilingData)
{
    constexpr int64_t ALIGN_NUM = 32 / sizeof(T);

    const int64_t totalNum = tilingData->totalNum;
    int64_t blockFactor = tilingData->blockFactor;
    if (blockFactor <= 0) {
        blockFactor = totalNum;
    }

    const int64_t blockOffset = static_cast<int64_t>(AscendC::GetBlockIdx()) * blockFactor;
    if (totalNum <= 0 || blockOffset >= totalNum) {
        this->blockLength_ = 0;
        this->ubLength_ = 0;
        this->loopCount_ = 0;
        return;
    }

    int64_t remaining = totalNum - blockOffset;
    this->blockLength_ = remaining < blockFactor ? remaining : blockFactor;

    int64_t ubLength = tilingData->ubFactor;
    if (ubLength <= 0) {
        ubLength = this->blockLength_;
    }
    ubLength = ((ubLength + ALIGN_NUM - 1) / ALIGN_NUM) * ALIGN_NUM;
    if (ubLength > this->blockLength_) {
        ubLength = ((this->blockLength_ + ALIGN_NUM - 1) / ALIGN_NUM) * ALIGN_NUM;
    }
    this->ubLength_ = ubLength;
    this->loopCount_ = (this->blockLength_ + this->ubLength_ - 1) / this->ubLength_;

    xGM_.SetGlobalBuffer((__gm__ T*)x + blockOffset, this->blockLength_);
    yGM_.SetGlobalBuffer((__gm__ T*)y + blockOffset, this->blockLength_);

    // 静态 UB 布局（每段按 32B 对齐）：
    //   fp32: x / y
    //   fp16: x / y / fX(float) / fT(float)
    const uint32_t tileBytes =
        ((static_cast<uint32_t>(this->ubLength_ * static_cast<int64_t>(sizeof(T))) + 31U) / 32U) * 32U;
    const uint32_t floatBytes =
        ((static_cast<uint32_t>(this->ubLength_ * static_cast<int64_t>(sizeof(float))) + 31U) / 32U) * 32U;

    uint32_t off = 0U;
    xLocal_ = LocalTensor<T>(TPosition::VECCALC, off, this->ubLength_);
    off += tileBytes;
    yLocal_ = LocalTensor<T>(TPosition::VECCALC, off, this->ubLength_);
    off += tileBytes;
    if constexpr (IsSameType<T, half>::value) {
        fX_ = LocalTensor<float>(TPosition::VECCALC, off, this->ubLength_);
        off += floatBytes;
        fT_ = LocalTensor<float>(TPosition::VECCALC, off, this->ubLength_);
    }
}

template <typename T>
__aicore__ inline void Silu<T>::CopyIn(int64_t gmOffset, int64_t currentNum)
{
    const uint32_t copyBytes = static_cast<uint32_t>(currentNum * static_cast<int64_t>(sizeof(T)));
    if (copyBytes % 32U == 0U) {
        DataCopy(xLocal_, xGM_[gmOffset], currentNum);
    } else {
        DataCopyExtParams copyParams(1U, copyBytes, 0U, 0U, 0U);
        DataCopyPadExtParams<T> padParams;
        DataCopyPad(xLocal_, xGM_[gmOffset], copyParams, padParams);
    }
}

template <typename T>
__aicore__ inline void Silu<T>::Compute(int64_t currentNum)
{
    const int32_t count = static_cast<int32_t>(currentNum);
    if constexpr (IsSameType<T, half>::value) {
        Cast(fX_, xLocal_, RoundMode::CAST_NONE, count);
        Muls(fT_, fX_, -1.0f, count);   // -x
        Exp(fT_, fT_, count);           // exp(-x)
        Adds(fT_, fT_, 1.0f, count);    // 1 + exp(-x)
        Div(fT_, fX_, fT_, count);      // x / (1 + exp(-x))
        Cast(yLocal_, fT_, RoundMode::CAST_RINT, count);
    } else {
        Muls(yLocal_, xLocal_, -1.0f, count);  // -x
        Exp(yLocal_, yLocal_, count);          // exp(-x)
        Adds(yLocal_, yLocal_, 1.0f, count);   // 1 + exp(-x)
        Div(yLocal_, xLocal_, yLocal_, count); // x / (1 + exp(-x))
    }
}

template <typename T>
__aicore__ inline void Silu<T>::CopyOut(int64_t gmOffset, int64_t currentNum)
{
    const uint32_t copyBytes = static_cast<uint32_t>(currentNum * static_cast<int64_t>(sizeof(T)));
    if (copyBytes % 32U == 0U) {
        DataCopy(yGM_[gmOffset], yLocal_, currentNum);
    } else {
        DataCopyExtParams copyParams(1U, copyBytes, 0U, 0U, 0U);
        DataCopyPad(yGM_[gmOffset], yLocal_, copyParams);
    }
}

template <typename T>
__aicore__ inline void Silu<T>::Process()
{
    if (this->blockLength_ <= 0 || this->ubLength_ <= 0) {
        return;
    }
    for (int64_t i = 0; i < this->loopCount_; i++) {
        if (i > 0) {
            // 上一 tile 的输出写回完成后，才能覆盖输入 buffer
            WaitFlag<HardEvent::MTE3_MTE2>(EV_MTE3_MTE2);
        }
        const int64_t gmOffset = i * this->ubLength_;
        const int64_t remaining = this->blockLength_ - gmOffset;
        const int64_t currentNum = remaining < this->ubLength_ ? remaining : this->ubLength_;

        CopyIn(gmOffset, currentNum);
        SetFlag<HardEvent::MTE2_V>(EV_MTE2_V);

        WaitFlag<HardEvent::MTE2_V>(EV_MTE2_V);
        Compute(currentNum);
        SetFlag<HardEvent::V_MTE3>(EV_V_MTE3);

        WaitFlag<HardEvent::V_MTE3>(EV_V_MTE3);
        CopyOut(gmOffset, currentNum);
        if (i + 1 < this->loopCount_) {
            SetFlag<HardEvent::MTE3_MTE2>(EV_MTE3_MTE2);
        }
    }
}

} // namespace NsSilu
#endif // SILU_H
