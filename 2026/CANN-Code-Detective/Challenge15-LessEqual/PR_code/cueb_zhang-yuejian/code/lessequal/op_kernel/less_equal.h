/*!
 * \file less_equal.h
 * \brief LessEqual 算子 kernel 类定义
 *
 * 计算公式：y = (x1 <= x2)，输出为 bool（1 字节/元素）
 * 小 Shape 低延迟路径：单核负载 128 元素对齐、单缓冲、双输入合并为一个队列、
 * Compare + Select 走 half 常量，最后一次性 Cast 到 uint8
 */

#ifndef LESS_EQUAL_H
#define LESS_EQUAL_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "less_equal_tiling_data.h"
#include "less_equal_tiling_key.h"

namespace NsLessEqual {

using namespace AscendC;

constexpr int32_t BUFFER_NUM = 1;       // 小 Shape 下双缓冲吃不满，单缓冲更省 UB 与同步
constexpr int64_t CMP_ALIGN_ELEMS = 128; // Compare / Select 向量指令的元素对齐粒度

template <typename T>
class LessEqual {
public:
    __aicore__ inline LessEqual() {}

    __aicore__ inline void Init(GM_ADDR x1, GM_ADDR x2, GM_ADDR y, const __gm__ LessEqualTilingData* tilingData);
    __aicore__ inline void Process();

private:
    __aicore__ inline void CopyIn(int64_t progress, int64_t currentNum);
    __aicore__ inline void Compute(int64_t currentNum);
    __aicore__ inline void CopyOut(int64_t progress, int64_t currentNum);

private:
    TPipe pipe;
    // x1、x2 合并到同一个队列，一次 Alloc/EnQue 承载两段数据，少一半核内同步
    TQue<QuePosition::VECIN, BUFFER_NUM> inQueX;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outQueY;

    TBuf<TPosition::VECCALC> maskBuf;   // Compare 产出的掩码
    TBuf<TPosition::VECCALC> trueBuf;   // 常量 1.0（half）
    TBuf<TPosition::VECCALC> falseBuf;  // 常量 0.0（half）
    TBuf<TPosition::VECCALC> selBuf;    // Select 结果（half）

    GlobalTensor<T> x1Gm;
    GlobalTensor<T> x2Gm;
    GlobalTensor<uint8_t> yGm;

    int64_t blockLength_ = 0;  // 本核处理的元素数
    int64_t ubLength_ = 0;     // 每轮 UB 处理的元素数
};

template <typename T>
__aicore__ inline void LessEqual<T>::Init(GM_ADDR x1, GM_ADDR x2, GM_ADDR y, const __gm__ LessEqualTilingData* tilingData)
{
    const int64_t startOffset = AscendC::GetBlockIdx() * tilingData->blockFactor;
    if (startOffset >= tilingData->totalNum) {
        this->blockLength_ = 0;
        this->ubLength_ = 0;
        return;
    }
    const int64_t remain = tilingData->totalNum - startOffset;
    this->blockLength_ = (remain < tilingData->blockFactor) ? remain : tilingData->blockFactor;
    this->ubLength_ = tilingData->ubFactor;

    x1Gm.SetGlobalBuffer((__gm__ T*)x1 + startOffset, this->blockLength_);
    x2Gm.SetGlobalBuffer((__gm__ T*)x2 + startOffset, this->blockLength_);
    yGm.SetGlobalBuffer((__gm__ uint8_t*)y + startOffset, this->blockLength_);

    // 输入队列按 2×ubLength 一次分配，前段放 x1、后段放 x2
    const uint32_t inBytes = static_cast<uint32_t>(2 * this->ubLength_ * static_cast<int64_t>(sizeof(T)));
    const uint32_t outBytes = static_cast<uint32_t>(this->ubLength_);
    const uint32_t maskBytes = static_cast<uint32_t>(((this->ubLength_ + 7) / 8 + 31) / 32 * 32);
    const uint32_t halfBytes = static_cast<uint32_t>(this->ubLength_ * static_cast<int64_t>(sizeof(half)));

    pipe.InitBuffer(inQueX, BUFFER_NUM, inBytes);
    pipe.InitBuffer(outQueY, BUFFER_NUM, outBytes);
    pipe.InitBuffer(maskBuf, maskBytes);
    pipe.InitBuffer(trueBuf, halfBytes);
    pipe.InitBuffer(falseBuf, halfBytes);
    pipe.InitBuffer(selBuf, halfBytes);
}

template <typename T>
__aicore__ inline void LessEqual<T>::CopyIn(int64_t progress, int64_t currentNum)
{
    LocalTensor<T> xLocal = inQueX.AllocTensor<T>();
    const int64_t offset = progress * this->ubLength_;
    DataCopy(xLocal, x1Gm[offset], static_cast<uint32_t>(currentNum));
    DataCopy(xLocal[this->ubLength_], x2Gm[offset], static_cast<uint32_t>(currentNum));
    inQueX.EnQue<T>(xLocal);
}

template <typename T>
__aicore__ inline void LessEqual<T>::Compute(int64_t currentNum)
{
    LocalTensor<T> xLocal = this->inQueX.template DeQue<T>();
    LocalTensor<uint8_t> yLocal = this->outQueY.template AllocTensor<uint8_t>();

    LocalTensor<uint8_t> maskLocal = this->maskBuf.template Get<uint8_t>();
    LocalTensor<half> trueLocal = this->trueBuf.template Get<half>();
    LocalTensor<half> falseLocal = this->falseBuf.template Get<half>();
    LocalTensor<half> selLocal = this->selBuf.template Get<half>();

    const int32_t calCount = static_cast<int32_t>((currentNum + CMP_ALIGN_ELEMS - 1) / CMP_ALIGN_ELEMS * CMP_ALIGN_ELEMS);

    Compare(maskLocal, xLocal, xLocal[this->ubLength_], CMPMODE::LE, calCount);
    Select(selLocal, maskLocal, trueLocal, falseLocal, SELMODE::VSEL_TENSOR_TENSOR_MODE, calCount);
    Cast(yLocal, selLocal, RoundMode::CAST_RINT, calCount);

    outQueY.EnQue<uint8_t>(yLocal);
    inQueX.FreeTensor(xLocal);
}

template <typename T>
__aicore__ inline void LessEqual<T>::CopyOut(int64_t progress, int64_t currentNum)
{
    LocalTensor<uint8_t> yLocal = outQueY.DeQue<uint8_t>();
    const int64_t offset = progress * this->ubLength_;
    if ((currentNum & 31) == 0) {
        DataCopy(yGm[offset], yLocal, static_cast<uint32_t>(currentNum));
    } else {
        DataCopyExtParams copyParams{1, static_cast<uint32_t>(currentNum), 0, 0, 0};
        DataCopyPad(yGm[offset], yLocal, copyParams);
    }
    outQueY.FreeTensor(yLocal);
}

template <typename T>
__aicore__ inline void LessEqual<T>::Process()
{
    if (this->blockLength_ <= 0 || this->ubLength_ <= 0) {
        return;
    }

    const int64_t loopCount = (this->blockLength_ + this->ubLength_ - 1) / this->ubLength_;
    for (int64_t i = 0; i < loopCount; i++) {
        const int64_t remain = this->blockLength_ - i * this->ubLength_;
        const int64_t currentNum = (remain < this->ubLength_) ? remain : this->ubLength_;

        // 先发 MTE2 搬运，再让 Vector 单元在搬运间隙填 1.0 / 0.0 常量
        CopyIn(i, currentNum);
        if (i == 0) {
            const int32_t calCount =
                static_cast<int32_t>((currentNum + CMP_ALIGN_ELEMS - 1) / CMP_ALIGN_ELEMS * CMP_ALIGN_ELEMS);
            LocalTensor<half> trueLocal = trueBuf.Get<half>();
            LocalTensor<half> falseLocal = falseBuf.Get<half>();
            Duplicate<half>(trueLocal, static_cast<half>(1.0), calCount);
            Duplicate<half>(falseLocal, static_cast<half>(0.0), calCount);
        }
        Compute(currentNum);
        CopyOut(i, currentNum);
    }
}

/* ================= 固定 Shape 直线快路径 =================
 * 题面 (8,2048)=16384、4 核每核 4096 元素时，丢掉 TPipe/队列那套运行时开销：
 * 静态 UB 偏移 + 单次 DataCopy（拆 8 个连续 burst）+ Compare/Select/Cast 三条
 * 向量指令 + 单次拷出，同步只用 MTE2_V / V_MTE3 / MTE3_S 三对事件。
 * 其余 Shape 仍走上面的通用队列路径。
 */
constexpr uint32_t FIXED_COUNT = 4096;      // 每核元素数
constexpr uint32_t FIXED_BLOCKS = 4;        // 固定路径使用核数
constexpr uint32_t REGION_GAP_BYTES = 256;  // UB 相邻区让出一个向量跨度，避读写同区

// mask = (x1 <= x2)；yF16 = mask ? 1.0h : 0h（标量模式省掉一个 0 常量张量）；yU8 = cast(yF16)
template <typename T>
__aicore__ inline void CompareFixedTile(const LocalTensor<T>& x1, const LocalTensor<T>& x2,
    const LocalTensor<uint8_t>& mask, const LocalTensor<half>& oneF16,
    const LocalTensor<half>& yF16, const LocalTensor<uint8_t>& yU8, uint32_t count)
{
    Compare(mask, x1, x2, CMPMODE::LE, count);
    Select(yF16, mask, oneF16, static_cast<half>(0.0f), SELMODE::VSEL_TENSOR_SCALAR_MODE, count);
    Cast(yU8, yF16, RoundMode::CAST_ROUND, count);
}

template <typename T>
__aicore__ inline void RunFixed4096(GM_ADDR x1, GM_ADDR x2, GM_ADDR y)
{
    const uint32_t block = static_cast<uint32_t>(AscendC::GetBlockIdx());
    if (block >= FIXED_BLOCKS) {
        return;
    }
    constexpr uint32_t count = FIXED_COUNT;
    const uint32_t offset = block * count;

    GlobalTensor<T> x1Gm;
    GlobalTensor<T> x2Gm;
    GlobalTensor<uint8_t> yGm;
    x1Gm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x1) + offset, count);
    x2Gm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x2) + offset, count);
    yGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(y) + offset, count);

    // 静态 UB 排布，全部 32B 对齐：x1 | 256B | x2 | 256B | oneF16 | 256B | yF16 | 256B | yU8 | 256B | mask
    LocalTensor<T> x1Local(TPosition::VECIN, 0, count);
    constexpr uint32_t x2Offset = count * static_cast<uint32_t>(sizeof(T)) + REGION_GAP_BYTES;
    LocalTensor<T> x2Local(TPosition::VECIN, x2Offset, count);
    constexpr uint32_t oneOffset = 2U * (count * static_cast<uint32_t>(sizeof(T)) + REGION_GAP_BYTES);
    LocalTensor<half> oneF16(TPosition::VECCALC, oneOffset, count);
    constexpr uint32_t yF16Offset = oneOffset + count * static_cast<uint32_t>(sizeof(half)) + REGION_GAP_BYTES;
    LocalTensor<half> yF16(TPosition::VECCALC, yF16Offset, count);
    constexpr uint32_t yU8Offset = yF16Offset + count * static_cast<uint32_t>(sizeof(half)) + REGION_GAP_BYTES;
    LocalTensor<uint8_t> yU8(TPosition::VECOUT, yU8Offset, count);
    constexpr uint32_t maskOffset = yU8Offset + count + REGION_GAP_BYTES;
    LocalTensor<uint8_t> mask(TPosition::VECCALC, maskOffset, count / 8U);

    // 整块搬运拆成 8 个相邻 burst，blockLen 以 32B 为单位，stride 全 0 即连续
    constexpr uint16_t bursts = 8U;
    static_assert((count * sizeof(T)) % (bursts * 32U) == 0U, "input burst layout not divisible");
    static_assert(count % (bursts * 32U) == 0U, "bool output burst layout not divisible");
    const DataCopyParams inParams{bursts, static_cast<uint16_t>(count * sizeof(T) / (bursts * 32U)), 0U, 0U};
    const DataCopyParams outParams{bursts, static_cast<uint16_t>(count / (bursts * 32U)), 0U, 0U};

    DataCopy(x1Local, x1Gm, inParams);
    DataCopy(x2Local, x2Gm, inParams);
    Duplicate(oneF16, static_cast<half>(1.0f), count);   // 与 MTE2 写区无交集，程序序安全
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);

    CompareFixedTile<T>(x1Local, x2Local, mask, oneF16, yF16, yU8, count);

    SetFlag<HardEvent::V_MTE3>(EVENT_ID1);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID1);
    DataCopy(yGm, yU8, outParams);

    // 出口等待最后一笔 GM 写回落地再退出标量段
    SetFlag<HardEvent::MTE3_S>(EVENT_ID2);
    WaitFlag<HardEvent::MTE3_S>(EVENT_ID2);
}

/*!
 * 统一入口：16384 且 4 核 × 4096 时走直线快路径，其余 Shape 回落到通用队列路径。
 */
template <typename T>
__aicore__ inline void RunLessEqual(GM_ADDR x1, GM_ADDR x2, GM_ADDR y,
    const __gm__ LessEqualTilingData* tilingData)
{
    if (tilingData->totalNum == 16384U && tilingData->blockFactor == 4096U) {
        RunFixed4096<T>(x1, x2, y);
        return;
    }
    LessEqual<T> op;
    op.Init(x1, x2, y, tilingData);
    op.Process();
}

} // namespace NsLessEqual
#endif // LESS_EQUAL_H
