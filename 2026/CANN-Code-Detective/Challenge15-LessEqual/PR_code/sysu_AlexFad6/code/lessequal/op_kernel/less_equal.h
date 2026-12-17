/*!
 * \file less_equal.h
 * \brief LessEqual 算子 kernel 类定义（静态 UB 布局 + 手动 SetFlag/WaitFlag 同步）
 *
 * 计算公式：y = (x1 <= x2)，逐元素比较，输出 bool（1 字节/元素，取值为 0/1）。
 *
 * 数据通路（910B / dav_c220）：
 *   Compare(x1, x2, CMPMODE::LE)  -> uint8 位掩码（1 bit/元素）
 *   Select(mask, 1.0张量, 0.0标量) -> half 的 1.0/0.0（标量模式，省一个常量 tile）
 *   Cast(half -> uint8)           -> bool 字节 0/1
 *   说明：c220 上 Select 仅支持 half/float，且不支持 float->uint8 的 Cast，
 *   因此先把掩码 Select 成 half 的 0/1，再 Cast 成 uint8。
 */

#ifndef LESSEQUAL_H
#define LESSEQUAL_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "less_equal_tiling_data.h"
#include "less_equal_tiling_key.h"

namespace NsLessEqual {

using namespace AscendC;

template <typename T>
class LessEqual {
public:
    __aicore__ inline LessEqual(){};

    __aicore__ inline void Init(GM_ADDR x1, GM_ADDR x2, GM_ADDR y, const LessEqualTilingData* tilingData);
    __aicore__ inline void Process();

private:
    __aicore__ inline void CopyIn(int64_t gmOffset, int64_t currentNum);
    __aicore__ inline void Compute(int64_t currentNum);
    __aicore__ inline void CopyOut(int64_t gmOffset, int64_t currentNum);

private:
    // 一个 vector repeat 覆盖的元素数（256B）
    static constexpr int64_t VEC_ELEMS_PER_REPEAT = 256 / static_cast<int64_t>(sizeof(T));

    static constexpr event_t EV_MTE2_V = EVENT_ID0;     // MTE2 -> V，输入就绪
    static constexpr event_t EV_V_MTE3 = EVENT_ID1;     // V -> MTE3，输出就绪
    static constexpr event_t EV_MTE3_MTE2 = EVENT_ID2;  // MTE3 -> MTE2，输入 buffer 可复用

    LocalTensor<T> x1Local_;
    LocalTensor<T> x2Local_;
    LocalTensor<half> oneLocal_;
    LocalTensor<half> selLocal_;
    LocalTensor<uint8_t> maskLocal_;
    LocalTensor<uint8_t> yLocal_;

    GlobalTensor<T> x1GM_;
    GlobalTensor<T> x2GM_;
    GlobalTensor<uint8_t> yGM_;

    int64_t blockLength_ = 0;
    int64_t ubLength_ = 0;
    int64_t loopCount_ = 0;
};

template <typename T>
__aicore__ inline void LessEqual<T>::Init(GM_ADDR x1, GM_ADDR x2, GM_ADDR y,
                                          const LessEqualTilingData* tilingData)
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
    // Compare/Select 的 count-mode 对"部分 repeat"的掩码处理不可靠，
    // 因此 UB 长度按完整 repeat 对齐，计算时按完整 repeat 下发，只回写真实元素。
    ubLength = ((ubLength + VEC_ELEMS_PER_REPEAT - 1) / VEC_ELEMS_PER_REPEAT) * VEC_ELEMS_PER_REPEAT;
    this->ubLength_ = ubLength;
    this->loopCount_ = (this->blockLength_ + this->ubLength_ - 1) / this->ubLength_;

    x1GM_.SetGlobalBuffer((__gm__ T*)x1 + blockOffset, this->blockLength_);
    x2GM_.SetGlobalBuffer((__gm__ T*)x2 + blockOffset, this->blockLength_);
    yGM_.SetGlobalBuffer((__gm__ uint8_t*)y + blockOffset, this->blockLength_);

    // 静态 UB 布局（每段按 32B 对齐）
    const uint32_t inSz = ((static_cast<uint32_t>(this->ubLength_ * static_cast<int64_t>(sizeof(T))) + 31U) / 32U) * 32U;
    const uint32_t halfSz = ((static_cast<uint32_t>(this->ubLength_ * static_cast<int64_t>(sizeof(half))) + 31U) / 32U) * 32U;
    const uint32_t maskBytes = static_cast<uint32_t>((this->ubLength_ + 7) / 8);
    const uint32_t maskSz = ((maskBytes + 31U) / 32U) * 32U;
    const uint32_t ySz = ((static_cast<uint32_t>(this->ubLength_) + 31U) / 32U) * 32U;

    uint32_t off = 0U;
    x1Local_ = LocalTensor<T>(TPosition::VECCALC, off, this->ubLength_);
    off += inSz;
    x2Local_ = LocalTensor<T>(TPosition::VECCALC, off, this->ubLength_);
    off += inSz;
    oneLocal_ = LocalTensor<half>(TPosition::VECCALC, off, this->ubLength_);
    off += halfSz;
    selLocal_ = LocalTensor<half>(TPosition::VECCALC, off, this->ubLength_);
    off += halfSz;
    maskLocal_ = LocalTensor<uint8_t>(TPosition::VECCALC, off, maskBytes);
    off += maskSz;
    yLocal_ = LocalTensor<uint8_t>(TPosition::VECCALC, off, this->ubLength_);

    // 常量 1.0（half），整个 kernel 只生成一次
    Duplicate(oneLocal_, static_cast<half>(1.0f), static_cast<uint32_t>(this->ubLength_));
}

template <typename T>
__aicore__ inline void LessEqual<T>::CopyIn(int64_t gmOffset, int64_t currentNum)
{
    const uint32_t copyBytes = static_cast<uint32_t>(currentNum * static_cast<int64_t>(sizeof(T)));
    if (copyBytes % 32U == 0U) {
        DataCopy(x1Local_, x1GM_[gmOffset], currentNum);
        DataCopy(x2Local_, x2GM_[gmOffset], currentNum);
    } else {
        DataCopyExtParams copyParams(1U, copyBytes, 0U, 0U, 0U);
        DataCopyPadExtParams<T> padParams;
        DataCopyPad(x1Local_, x1GM_[gmOffset], copyParams, padParams);
        DataCopyPad(x2Local_, x2GM_[gmOffset], copyParams, padParams);
    }
}

template <typename T>
__aicore__ inline void LessEqual<T>::Compute(int64_t currentNum)
{
    // round-up 到完整 repeat，丢弃尾部多余的输出（只回写 currentNum 个字节）
    const int64_t padded = ((currentNum + VEC_ELEMS_PER_REPEAT - 1) / VEC_ELEMS_PER_REPEAT) * VEC_ELEMS_PER_REPEAT;
    const uint32_t count = static_cast<uint32_t>(padded);
    Compare(maskLocal_, x1Local_, x2Local_, CMPMODE::LE, count);
    Select(selLocal_, maskLocal_, oneLocal_, static_cast<half>(0.0f), SELMODE::VSEL_TENSOR_SCALAR_MODE, count);
    Cast(yLocal_, selLocal_, RoundMode::CAST_RINT, count);
}

template <typename T>
__aicore__ inline void LessEqual<T>::CopyOut(int64_t gmOffset, int64_t currentNum)
{
    // y 为 uint8，元素数等于字节数
    const uint32_t copyBytes = static_cast<uint32_t>(currentNum);
    if (copyBytes % 32U == 0U) {
        DataCopy(yGM_[gmOffset], yLocal_, currentNum);
    } else {
        DataCopyExtParams copyParams(1U, copyBytes, 0U, 0U, 0U);
        DataCopyPad(yGM_[gmOffset], yLocal_, copyParams);
    }
}

template <typename T>
__aicore__ inline void LessEqual<T>::Process()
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

} // namespace NsLessEqual
#endif // LESSEQUAL_H
