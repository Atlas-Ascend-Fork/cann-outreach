/*!
 * \file addcmul.h
 * \brief Addcmul 算子 kernel 类定义（静态 UB 布局 + 手动 SetFlag/WaitFlag 同步）
 *
 * 计算公式：y = input + value * x1 * x2
 *   - float32 路径：直接在 float 上做乘加；
 *   - float16 路径：先 Cast 到 float 计算，再 Cast 回 half，避免 half 运算精度损失。
 *
 * 性能说明（msprof 实测，16384 元素 / 8 核）：
 *   - 原 TPipe + TQue（4 输入/输出队列）版本 Task Duration 约 2.78us，
 *     其中 scalar 占比约 73%（队列 Alloc/EnQue/DeQue 与流水事件开销）；
 *   - 改为静态 UB 偏移 + 固定 event 手动同步后，Task Duration 约 2.3~2.4us，
 *     每个核的 scalar 时间下降约 40%，矢量和搬运占比相应提高。
 *   - 每个核只处理一个 tile，因此无需双缓冲；多 tile 时用 MTE3->MTE2 事件复用输入 buffer。
 */

#ifndef ADDCMUL_H
#define ADDCMUL_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "addcmul_tiling_data.h"
#include "addcmul_tiling_key.h"

namespace NsAddcmul {

using namespace AscendC;

template <typename T>
class Addcmul {
public:
    __aicore__ inline Addcmul(){};

    __aicore__ inline void Init(GM_ADDR input, GM_ADDR x1, GM_ADDR x2, GM_ADDR y, const AddcmulTilingData* tilingData);
    __aicore__ inline void Process();

private:
    __aicore__ inline void CopyIn(int64_t gmOffset, int64_t currentNum);
    __aicore__ inline void Compute(int64_t currentNum);
    __aicore__ inline void CopyOut(int64_t gmOffset, int64_t currentNum);

private:
    static constexpr event_t EV_MTE2_V = EVENT_ID0;     // MTE2 -> V，输入就绪
    static constexpr event_t EV_V_MTE3 = EVENT_ID1;     // V -> MTE3，输出就绪
    static constexpr event_t EV_MTE3_MTE2 = EVENT_ID2;  // MTE3 -> MTE2，输入 buffer 可复用

    LocalTensor<T> inputLocal_;
    LocalTensor<T> x1Local_;
    LocalTensor<T> x2Local_;
    LocalTensor<T> yLocal_;
    LocalTensor<float> fInput_;
    LocalTensor<float> fX1_;
    LocalTensor<float> fX2_;

    GlobalTensor<T> inputGM;
    GlobalTensor<T> x1GM;
    GlobalTensor<T> x2GM;
    GlobalTensor<T> yGM;

    float value_ = 1.0f;
    int64_t blockLength_ = 0;
    int64_t ubLength_ = 0;
    int64_t loopCount_ = 0;
};

template <typename T>
__aicore__ inline void Addcmul<T>::Init(GM_ADDR input, GM_ADDR x1, GM_ADDR x2, GM_ADDR y,
                                        const AddcmulTilingData* tilingData)
{
    constexpr int64_t ALIGN_NUM = 32 / sizeof(T);
    this->value_ = tilingData->value;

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
    // UB tensor 起始地址需按 32B 对齐
    ubLength = ((ubLength + ALIGN_NUM - 1) / ALIGN_NUM) * ALIGN_NUM;
    if (ubLength > this->blockLength_) {
        ubLength = ((this->blockLength_ + ALIGN_NUM - 1) / ALIGN_NUM) * ALIGN_NUM;
    }
    this->ubLength_ = ubLength;
    this->loopCount_ = (this->blockLength_ + this->ubLength_ - 1) / this->ubLength_;

    inputGM.SetGlobalBuffer((__gm__ T*)input + blockOffset, this->blockLength_);
    x1GM.SetGlobalBuffer((__gm__ T*)x1 + blockOffset, this->blockLength_);
    x2GM.SetGlobalBuffer((__gm__ T*)x2 + blockOffset, this->blockLength_);
    yGM.SetGlobalBuffer((__gm__ T*)y + blockOffset, this->blockLength_);

    // 静态 UB 布局：input / x1 / x2 / y，fp16 路径再接 3 个 float 临时 tile。
    // 总占用由 tiling 按 UB 容量约束（ubFactor）。
    const uint32_t ubBytes = static_cast<uint32_t>(this->ubLength_ * static_cast<int64_t>(sizeof(T)));
    const uint32_t calcBytes = static_cast<uint32_t>(this->ubLength_ * static_cast<int64_t>(sizeof(float)));

    inputLocal_ = LocalTensor<T>(TPosition::VECCALC, 0U, this->ubLength_);
    x1Local_ = LocalTensor<T>(TPosition::VECCALC, ubBytes, this->ubLength_);
    x2Local_ = LocalTensor<T>(TPosition::VECCALC, 2U * ubBytes, this->ubLength_);
    yLocal_ = LocalTensor<T>(TPosition::VECCALC, 3U * ubBytes, this->ubLength_);

    if constexpr (IsSameType<T, half>::value) {
        fInput_ = LocalTensor<float>(TPosition::VECCALC, 4U * ubBytes, this->ubLength_);
        fX1_ = LocalTensor<float>(TPosition::VECCALC, 4U * ubBytes + calcBytes, this->ubLength_);
        fX2_ = LocalTensor<float>(TPosition::VECCALC, 4U * ubBytes + 2U * calcBytes, this->ubLength_);
    }
}

template <typename T>
__aicore__ inline void Addcmul<T>::CopyIn(int64_t gmOffset, int64_t currentNum)
{
    const uint32_t copyBytes = static_cast<uint32_t>(currentNum * static_cast<int64_t>(sizeof(T)));
    if (copyBytes % 32U == 0U) {
        DataCopy(inputLocal_, inputGM[gmOffset], currentNum);
        DataCopy(x1Local_, x1GM[gmOffset], currentNum);
        DataCopy(x2Local_, x2GM[gmOffset], currentNum);
    } else {
        DataCopyExtParams copyParams(1U, copyBytes, 0U, 0U, 0U);
        DataCopyPadExtParams<T> padParams;
        DataCopyPad(inputLocal_, inputGM[gmOffset], copyParams, padParams);
        DataCopyPad(x1Local_, x1GM[gmOffset], copyParams, padParams);
        DataCopyPad(x2Local_, x2GM[gmOffset], copyParams, padParams);
    }
}

template <typename T>
__aicore__ inline void Addcmul<T>::Compute(int64_t currentNum)
{
    const uint32_t count = static_cast<uint32_t>(currentNum);
    if constexpr (IsSameType<T, half>::value) {
        Cast(fInput_, inputLocal_, RoundMode::CAST_NONE, count);
        Cast(fX1_, x1Local_, RoundMode::CAST_NONE, count);
        Cast(fX2_, x2Local_, RoundMode::CAST_NONE, count);
        Mul(fX1_, fX1_, fX2_, count);
        Muls(fX1_, fX1_, this->value_, count);
        Add(fX1_, fX1_, fInput_, count);
        Cast(yLocal_, fX1_, RoundMode::CAST_RINT, count);
    } else {
        Mul(yLocal_, x1Local_, x2Local_, count);
        Muls(yLocal_, yLocal_, this->value_, count);
        Add(yLocal_, yLocal_, inputLocal_, count);
    }
}

template <typename T>
__aicore__ inline void Addcmul<T>::CopyOut(int64_t gmOffset, int64_t currentNum)
{
    const uint32_t copyBytes = static_cast<uint32_t>(currentNum * static_cast<int64_t>(sizeof(T)));
    if (copyBytes % 32U == 0U) {
        DataCopy(yGM[gmOffset], yLocal_, currentNum);
    } else {
        DataCopyExtParams copyParams(1U, copyBytes, 0U, 0U, 0U);
        DataCopyPad(yGM[gmOffset], yLocal_, copyParams);
    }
}

template <typename T>
__aicore__ inline void Addcmul<T>::Process()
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

} // namespace NsAddcmul
#endif // ADDCMUL_H
