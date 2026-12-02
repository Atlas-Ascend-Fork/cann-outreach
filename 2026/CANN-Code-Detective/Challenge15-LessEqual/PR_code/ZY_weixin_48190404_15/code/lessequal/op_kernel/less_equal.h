/*!
 * \file less_equal.h
 * \brief LessEqual 算子 kernel 类定义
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
constexpr int64_t BLOCK_BYTES = 32;
constexpr int64_t VEC_BYTES = 256; // Compare/Select 前 n 个接口按 256B 对齐生效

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

    __aicore__ inline int64_t AlignUp(int64_t value, int64_t align)
    {
        return (value + align - 1) / align * align;
    }

private:
    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueueX1;
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueueX2;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outputQueueY;

    // Compare 位掩码 + Select 的 1/0 源 + 选择结果；float 分支需 half 中转后转 uint8
    TBuf<TPosition::VECCALC> maskBuf;
    TBuf<TPosition::VECCALC> onesBuf;
    TBuf<TPosition::VECCALC> selectBuf;
    TBuf<TPosition::VECCALC> halfBuf;

    GlobalTensor<T> inputGMX1;
    GlobalTensor<T> inputGMX2;
    GlobalTensor<uint8_t> outputGMY;

    int64_t blockLength_ = 0;
    int64_t ubLength_ = 0;
    int64_t alignElems_ = 1;
};

template <typename T>
__aicore__ inline void LessEqual<T>::Init(GM_ADDR x1, GM_ADDR x2, GM_ADDR y, const LessEqualTilingData* tilingData)
{
    alignElems_ = VEC_BYTES / static_cast<int64_t>(sizeof(T)); // float:64, half:128

    blockLength_ = 0;
    ubLength_ = (tilingData->ubFactor > 0) ? tilingData->ubFactor : tilingData->blockFactor;
    if (ubLength_ <= 0) {
        ubLength_ = alignElems_;
    }

    const int64_t blockIdx = static_cast<int64_t>(GetBlockIdx());
    const int64_t offset = blockIdx * tilingData->blockFactor;
    if (offset >= tilingData->totalNum) {
        return; // 多余的核空跑
    }
    const int64_t remain = tilingData->totalNum - offset;
    blockLength_ = (remain < tilingData->blockFactor) ? remain : tilingData->blockFactor;
    if (blockLength_ <= 0) {
        return;
    }
    if (ubLength_ > blockLength_) {
        ubLength_ = AlignUp(blockLength_, alignElems_);
    }
    if (ubLength_ < alignElems_) {
        ubLength_ = alignElems_;
    }
    ubLength_ = AlignUp(ubLength_, alignElems_);

    const int64_t gmLength = AlignUp(blockLength_, alignElems_);
    inputGMX1.SetGlobalBuffer((__gm__ T*)x1 + offset, gmLength);
    inputGMX2.SetGlobalBuffer((__gm__ T*)x2 + offset, gmLength);
    outputGMY.SetGlobalBuffer((__gm__ uint8_t*)y + offset, gmLength);

    const uint32_t inBytes = static_cast<uint32_t>(ubLength_ * static_cast<int64_t>(sizeof(T)));
    pipe.InitBuffer(inputQueueX1, BUFFER_NUM, inBytes);
    pipe.InitBuffer(inputQueueX2, BUFFER_NUM, inBytes);
    pipe.InitBuffer(outputQueueY, BUFFER_NUM, static_cast<uint32_t>(ubLength_)); // bool: 1B/元素
    pipe.InitBuffer(maskBuf, static_cast<uint32_t>(AlignUp(ubLength_ / 8, BLOCK_BYTES)));
    pipe.InitBuffer(onesBuf, inBytes);
    pipe.InitBuffer(selectBuf, inBytes);
    if constexpr (sizeof(T) == sizeof(float)) {
        pipe.InitBuffer(halfBuf, static_cast<uint32_t>(ubLength_ * sizeof(half)));
    }
}

template <typename T>
__aicore__ inline void LessEqual<T>::CopyIn(int64_t progress, int64_t currentNum)
{
    LocalTensor<T> x1Local = inputQueueX1.AllocTensor<T>();
    LocalTensor<T> x2Local = inputQueueX2.AllocTensor<T>();
    const int64_t offset = progress * ubLength_;
    const int64_t copyNum = AlignUp(currentNum, alignElems_);
    DataCopy(x1Local, inputGMX1[offset], static_cast<uint32_t>(copyNum));
    DataCopy(x2Local, inputGMX2[offset], static_cast<uint32_t>(copyNum));
    inputQueueX1.EnQue(x1Local);
    inputQueueX2.EnQue(x2Local);
}

template <typename T>
__aicore__ inline void LessEqual<T>::Compute(int64_t currentNum)
{
    const uint32_t count = static_cast<uint32_t>(AlignUp(currentNum, alignElems_));
    LocalTensor<T> x1Local = inputQueueX1.DeQue<T>();
    LocalTensor<T> x2Local = inputQueueX2.DeQue<T>();
    LocalTensor<uint8_t> mask = maskBuf.Get<uint8_t>();
    LocalTensor<T> ones = onesBuf.Get<T>();
    LocalTensor<T> selected = selectBuf.Get<T>();
    LocalTensor<uint8_t> yLocal = outputQueueY.AllocTensor<uint8_t>();

    // x1 <= x2 -> 位掩码；mask 位为 1 时选 1，否则选 0
    Compare(mask, x1Local, x2Local, CMPMODE::LE, count);
    Duplicate(ones, static_cast<T>(1), static_cast<int32_t>(count));
    Select(selected, mask, ones, static_cast<T>(0), SELMODE::VSEL_TENSOR_SCALAR_MODE, count);

    // Select 仅支持 half/float，先落到 half 再按 uint8(bool) 写出
    if constexpr (sizeof(T) == sizeof(float)) {
        LocalTensor<half> halfLocal = halfBuf.Get<half>();
        Cast(halfLocal, selected, RoundMode::CAST_NONE, count);
        Cast(yLocal, halfLocal, RoundMode::CAST_RINT, count);
    } else {
        Cast(yLocal, selected, RoundMode::CAST_RINT, count);
    }

    outputQueueY.EnQue(yLocal);
    inputQueueX1.FreeTensor(x1Local);
    inputQueueX2.FreeTensor(x2Local);
}

template <typename T>
__aicore__ inline void LessEqual<T>::CopyOut(int64_t progress, int64_t currentNum)
{
    LocalTensor<uint8_t> yLocal = outputQueueY.DeQue<uint8_t>();
    DataCopy(outputGMY[progress * ubLength_], yLocal, static_cast<uint32_t>(currentNum));
    outputQueueY.FreeTensor(yLocal);
}

template <typename T>
__aicore__ inline void LessEqual<T>::Process()
{
    if (blockLength_ <= 0) {
        return;
    }
    const int64_t loopCount = (blockLength_ + ubLength_ - 1) / ubLength_;
    for (int64_t progress = 0; progress < loopCount; ++progress) {
        const int64_t remain = blockLength_ - progress * ubLength_;
        const int64_t currentNum = (remain < ubLength_) ? remain : ubLength_;
        CopyIn(progress, currentNum);
        Compute(currentNum);
        CopyOut(progress, currentNum);
    }
}

} // namespace NsLessEqual
#endif // LESSEQUAL_H
