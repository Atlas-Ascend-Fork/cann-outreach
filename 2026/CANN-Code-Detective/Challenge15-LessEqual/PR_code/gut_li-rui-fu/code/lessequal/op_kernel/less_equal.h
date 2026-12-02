/*!
 * \file less_equal.h
 * \brief LessEqual 算子 kernel 类定义
 *
 * 语义：y = (x1 <= x2)，逐元素，输出为 bool（1 字节/元素，字节值必须 ∈ {0, 1}）。
 *
 * 实现路线（Compare -> Select -> Cast）：
 *   1. Compare(mask, x1, x2, CMPMODE::LE, nCmp)：结果为 1 bit/元素（不是 1 字节 bool），
 *      910B 上 count 需 256 字节对齐（fp32 64 元素 / fp16 128 元素整数倍），故 nCmp 向上对齐；
 *      DataCopyPad 只搬真实长度 currentNum，[currentNum, nCmp) 不属于有效数据：CopyIn 在尾块
 *      先整块清零再由 DataCopyPad 覆盖有效前缀，使 Compare 读到的对齐区是确定的 0（而非 UB 残留），
 *      对齐区比较结果对应的输出字节不落盘（CopyOut 只写真实长度）。
 *   2. Select(resH, mask, onesH, 0.0, VSEL_TENSOR_SCALAR_MODE, nCmp)：mask 位为 1 取 onesH(1.0)，否则取 0.0；
 *   3. Cast(yU8, resH, CAST_RINT, nCmp)：half -> uint8 得到精确的 1/0 字节。
 *   注意：不能把 Compare 的位打包结果直接当 bool 输出（1 bit/元素 != 1 字节/元素）。
 */

#ifndef LESSEQUAL_H
#define LESSEQUAL_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "less_equal_tiling_data.h"
#include "less_equal_tiling_key.h"

namespace NsLessEqual {

using namespace AscendC;

constexpr int32_t BUFFER_NUM = 2;
constexpr int32_t BITS_PER_BYTE = 8;        // Compare 输出 1 bit/元素，按位打包
constexpr int32_t MASK_BUF_ALIGN_BYTES = 32;  // mask 缓冲区按 32B（UB 对齐粒度）向上取整

template <typename T>
class LessEqual {
public:
    __aicore__ inline LessEqual(){};

    __aicore__ inline void Init(GM_ADDR x1, GM_ADDR x2, GM_ADDR y, const LessEqualTilingData* tilingData);
    __aicore__ inline void Process();

private:
    __aicore__ inline void CopyIn(int64_t progress, int64_t currentNum);
    __aicore__ inline void CopyOut(int64_t progress, int64_t currentNum);
    __aicore__ inline void Compute(int64_t currentNum);

private:
    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueueX1;
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueueX2;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outputQueueY;
    TBuf<TPosition::VECCALC> maskBuf;      // Compare 的位打包结果（1 bit/元素）
    TBuf<TPosition::VECCALC> resHalfBuf;   // Select 出来的 half 0.0/1.0
    TBuf<TPosition::VECCALC> onesHalfBuf;  // 常量 half 1.0

    GlobalTensor<T> inputGMX1;
    GlobalTensor<T> inputGMX2;
    GlobalTensor<uint8_t> outputGMY;

    int64_t blockLength_ = 0;
    int64_t ubLength_ = 0;
};

template <typename T>
__aicore__ inline void LessEqual<T>::Init(GM_ADDR x1, GM_ADDR x2, GM_ADDR y, const LessEqualTilingData* tilingData)
{
    const int64_t blockIdx = static_cast<int64_t>(GetBlockIdx());
    const int64_t offset = tilingData->blockFactor * blockIdx;
    const int64_t remainder = tilingData->totalNum - offset;
    blockLength_ = (remainder > tilingData->blockFactor) ? tilingData->blockFactor : remainder;
    if (blockLength_ < 0) {
        blockLength_ = 0;
    }
    ubLength_ = tilingData->ubFactor;
    if (blockLength_ <= 0) {
        return;
    }
    inputGMX1.SetGlobalBuffer((__gm__ T*)x1 + offset, blockLength_);
    inputGMX2.SetGlobalBuffer((__gm__ T*)x2 + offset, blockLength_);
    outputGMY.SetGlobalBuffer((__gm__ uint8_t*)y + offset, blockLength_);

    pipe.InitBuffer(inputQueueX1, BUFFER_NUM, ubLength_ * sizeof(T));
    pipe.InitBuffer(inputQueueX2, BUFFER_NUM, ubLength_ * sizeof(T));
    pipe.InitBuffer(outputQueueY, BUFFER_NUM, ubLength_);  // bool：1 字节/元素
    pipe.InitBuffer(maskBuf, ((ubLength_ / BITS_PER_BYTE) + MASK_BUF_ALIGN_BYTES) / MASK_BUF_ALIGN_BYTES *
                                 MASK_BUF_ALIGN_BYTES);
    pipe.InitBuffer(resHalfBuf, ubLength_ * sizeof(half));
    pipe.InitBuffer(onesHalfBuf, ubLength_ * sizeof(half));
    // 常量 1.0 与数据无关，按最大分块长度填充一次即可（Compute 每轮复用前 count 个元素）。
    Duplicate(onesHalfBuf.Get<half>(), static_cast<half>(1.0f), static_cast<int32_t>(ubLength_));
}

template <typename T>
__aicore__ inline void LessEqual<T>::CopyIn(int64_t progress, int64_t currentNum)
{
    LocalTensor<T> x1Local = inputQueueX1.template AllocTensor<T>();
    LocalTensor<T> x2Local = inputQueueX2.template AllocTensor<T>();
    if (currentNum < ubLength_) {
        // 尾块（本轮 currentNum 小于分块长度）：Compare 的 count 会向上对齐到 alignedNum > currentNum，
        // 读到 [currentNum, alignedNum) 区间。该区间不属于有效数据，先把整块 UB 清零，再由
        // DataCopyPad 覆盖 [0, currentNum) 的有效前缀（不足 32B 的 dummy 由搬运接口写入确定值），
        // 从而保证 Compare 不会读到未初始化的 UB 内容。
        Duplicate(x1Local, static_cast<T>(0.0f), static_cast<int32_t>(ubLength_));
        Duplicate(x2Local, static_cast<T>(0.0f), static_cast<int32_t>(ubLength_));
        // Vector 写完成后才允许 MTE2 覆盖写同一地址（V -> MTE2 流水同步）
        event_t eventIdVToMte2 = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_MTE2));
        SetFlag<HardEvent::V_MTE2>(eventIdVToMte2);
        WaitFlag<HardEvent::V_MTE2>(eventIdVToMte2);
    }
    DataCopyExtParams copyParams{1, static_cast<uint32_t>(currentNum * sizeof(T)), 0, 0, 0};
    const DataCopyPadExtParams<T> padParams{false, 0, 0, 0};
    DataCopyPad(x1Local, inputGMX1[progress * ubLength_], copyParams, padParams);
    DataCopyPad(x2Local, inputGMX2[progress * ubLength_], copyParams, padParams);
    inputQueueX1.EnQue(x1Local);
    inputQueueX2.EnQue(x2Local);
}

template <typename T>
__aicore__ inline void LessEqual<T>::Compute(int64_t currentNum)
{
    // Compare 在 910B 上要求 count 个元素占 256 字节对齐：fp32 = 64 元素、fp16 = 128 元素整数倍。
    // 尾块的对齐区 [currentNum, alignedNum) 已由 CopyIn 清零，读到的是确定值 0；其比较结果位
    // 对应的输出字节由 CopyOut 按真实长度丢弃，不影响输出。
    constexpr int64_t cmpAlignElems = 256 / static_cast<int64_t>(sizeof(T));
    const int64_t alignedNum = (currentNum + cmpAlignElems - 1) / cmpAlignElems * cmpAlignElems;
    const uint32_t count = static_cast<uint32_t>(alignedNum);

    LocalTensor<T> x1Local = inputQueueX1.template DeQue<T>();
    LocalTensor<T> x2Local = inputQueueX2.template DeQue<T>();
    LocalTensor<uint8_t> yLocal = outputQueueY.template AllocTensor<uint8_t>();
    LocalTensor<uint8_t> maskLocal = maskBuf.Get<uint8_t>();
    LocalTensor<half> resHalf = resHalfBuf.Get<half>();
    LocalTensor<half> onesHalf = onesHalfBuf.Get<half>();

    Compare(maskLocal, x1Local, x2Local, CMPMODE::LE, count);
    // onesHalf 已在 Init 中按 ubLength_ 填充 1.0，此处直接复用前 count 个元素。
    Select(resHalf, maskLocal, onesHalf, static_cast<half>(0.0f), SELMODE::VSEL_TENSOR_SCALAR_MODE, count);
    Cast(yLocal, resHalf, RoundMode::CAST_RINT, count);

    outputQueueY.EnQue(yLocal);
    inputQueueX1.FreeTensor(x1Local);
    inputQueueX2.FreeTensor(x2Local);
}

template <typename T>
__aicore__ inline void LessEqual<T>::CopyOut(int64_t progress, int64_t currentNum)
{
    LocalTensor<uint8_t> yLocal = outputQueueY.template DeQue<uint8_t>();
    DataCopyExtParams copyParams{1, static_cast<uint32_t>(currentNum), 0, 0, 0};  // 1 字节/元素
    DataCopyPad(outputGMY[progress * ubLength_], yLocal, copyParams);
    outputQueueY.FreeTensor(yLocal);
}

template <typename T>
__aicore__ inline void LessEqual<T>::Process()
{
    if (blockLength_ <= 0 || ubLength_ <= 0) {
        return;
    }
    const int64_t loopCount = (blockLength_ + ubLength_ - 1) / ubLength_;
    for (int64_t i = 0; i < loopCount; ++i) {
        const int64_t currentNum = (i == (loopCount - 1)) ? (blockLength_ - ubLength_ * i) : ubLength_;
        CopyIn(i, currentNum);
        Compute(currentNum);
        CopyOut(i, currentNum);
    }
}

} // namespace NsLessEqual
#endif // LESSEQUAL_H
