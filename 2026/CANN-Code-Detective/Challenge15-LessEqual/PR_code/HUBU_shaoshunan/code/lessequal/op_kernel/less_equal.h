/*!
 * \file less_equal.h
 * \brief LessEqual 算子 kernel 类定义
 */

#ifndef LESSEQUAL_H
#define LESSEQUAL_H

#include <type_traits>
#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "less_equal_tiling_data.h"
#include "less_equal_tiling_key.h"

namespace NsLessEqual {

using namespace AscendC;

constexpr int32_t BUFFER_NUM = 2;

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
    TBuf<TPosition::VECCALC> maskBuf;
    TBuf<TPosition::VECCALC> onesBuf;
    TBuf<TPosition::VECCALC> selectBuf;
    TBuf<TPosition::VECCALC> castBuf;

    GlobalTensor<T> inputGMX1;
    GlobalTensor<T> inputGMX2;
    GlobalTensor<uint8_t> outputGMY;

    int64_t blockLength_ = 0;
    int64_t ubLength_ = 0;
};

template <typename T>
__aicore__ inline void LessEqual<T>::Init(GM_ADDR x1, GM_ADDR x2, GM_ADDR y, const LessEqualTilingData* tilingData)
{
    const int64_t blockIdx = static_cast<int64_t>(AscendC::GetBlockIdx());
    blockLength_ = tilingData->totalNum - blockIdx * tilingData->blockFactor;
    if (blockLength_ > tilingData->blockFactor) {
        blockLength_ = tilingData->blockFactor;
    }
    if (blockLength_ < 0) {
        blockLength_ = 0;
    }
    ubLength_ = tilingData->ubFactor;
    if (ubLength_ <= 0) {
        ubLength_ = 1;
    }

    const int64_t offset = blockIdx * tilingData->blockFactor;
    inputGMX1.SetGlobalBuffer((__gm__ T*)x1 + offset, blockLength_);
    inputGMX2.SetGlobalBuffer((__gm__ T*)x2 + offset, blockLength_);
    outputGMY.SetGlobalBuffer((__gm__ uint8_t*)y + offset, blockLength_);

    pipe.InitBuffer(inputQueueX1, BUFFER_NUM, ubLength_ * sizeof(T));
    pipe.InitBuffer(inputQueueX2, BUFFER_NUM, ubLength_ * sizeof(T));
    pipe.InitBuffer(outputQueueY, BUFFER_NUM, ubLength_ * sizeof(uint8_t));
    // Compare 的输出为按 bit 存储的 mask，按 32 字节对齐申请
    const int64_t maskBytes = ((ubLength_ + 7) / 8 + 31) / 32 * 32;
    pipe.InitBuffer(maskBuf, maskBytes);
    pipe.InitBuffer(onesBuf, ubLength_ * sizeof(T));
    pipe.InitBuffer(selectBuf, ubLength_ * sizeof(T));
    if constexpr (std::is_same<T, float>::value) {
        pipe.InitBuffer(castBuf, ubLength_ * sizeof(half));
    }
}

template <typename T>
__aicore__ inline void LessEqual<T>::CopyIn(int64_t progress, int64_t currentNum)
{
    LocalTensor<T> x1Local = inputQueueX1.AllocTensor<T>();
    LocalTensor<T> x2Local = inputQueueX2.AllocTensor<T>();
    DataCopy(x1Local, inputGMX1[progress * ubLength_], currentNum);
    DataCopy(x2Local, inputGMX2[progress * ubLength_], currentNum);
    inputQueueX1.EnQue(x1Local);
    inputQueueX2.EnQue(x2Local);
}

template <typename T>
__aicore__ inline void LessEqual<T>::Compute(int64_t currentNum)
{
    LocalTensor<T> x1Local = inputQueueX1.DeQue<T>();
    LocalTensor<T> x2Local = inputQueueX2.DeQue<T>();
    LocalTensor<uint8_t> maskLocal = maskBuf.Get<uint8_t>();
    const uint32_t count = static_cast<uint32_t>(currentNum);

    // 1. 逐元素比较 x1 <= x2，结果以 bit mask 形式写入 maskLocal
    Compare(maskLocal, x1Local, x2Local, CMPMODE::LE, count);
    PipeBarrier<PIPE_V>();

    // 2. 构造全 1 向量，按 mask 选择出 1.0 / 0.0
    LocalTensor<T> onesLocal = onesBuf.Get<T>();
    Duplicate(onesLocal, static_cast<T>(1), count);
    PipeBarrier<PIPE_V>();

    LocalTensor<uint8_t> yLocal = outputQueueY.AllocTensor<uint8_t>();
    if constexpr (std::is_same<T, half>::value) {
        LocalTensor<half> selectLocal = selectBuf.Get<half>();
        Select(selectLocal, maskLocal, onesLocal, static_cast<half>(0), SELMODE::VSEL_TENSOR_SCALAR_MODE, count);
        PipeBarrier<PIPE_V>();
        Cast(yLocal, selectLocal, RoundMode::CAST_NONE, count);
    } else {
        LocalTensor<float> selectLocal = selectBuf.Get<float>();
        Select(selectLocal, maskLocal, onesLocal, static_cast<float>(0), SELMODE::VSEL_TENSOR_SCALAR_MODE, count);
        PipeBarrier<PIPE_V>();
        // 910B 不支持 float 直接转 uint8，经 half 中转
        LocalTensor<half> castLocal = castBuf.Get<half>();
        Cast(castLocal, selectLocal, RoundMode::CAST_NONE, count);
        PipeBarrier<PIPE_V>();
        Cast(yLocal, castLocal, RoundMode::CAST_NONE, count);
    }
    PipeBarrier<PIPE_V>();
    outputQueueY.EnQue(yLocal);

    inputQueueX1.FreeTensor(x1Local);
    inputQueueX2.FreeTensor(x2Local);
}

template <typename T>
__aicore__ inline void LessEqual<T>::CopyOut(int64_t progress, int64_t currentNum)
{
    LocalTensor<uint8_t> yLocal = outputQueueY.DeQue<uint8_t>();
    DataCopy(outputGMY[progress * ubLength_], yLocal, currentNum);
    outputQueueY.FreeTensor(yLocal);
}

template <typename T>
__aicore__ inline void LessEqual<T>::Process()
{
    if (blockLength_ <= 0) {
        return;
    }
    const int64_t loopCount = (blockLength_ + ubLength_ - 1) / ubLength_;
    for (int64_t i = 0; i < loopCount; ++i) {
        int64_t currentNum = ubLength_;
        if (i == loopCount - 1) {
            currentNum = blockLength_ - i * ubLength_;
        }
        CopyIn(i, currentNum);
        Compute(currentNum);
        CopyOut(i, currentNum);
    }
}

} // namespace NsLessEqual
#endif // LESSEQUAL_H
