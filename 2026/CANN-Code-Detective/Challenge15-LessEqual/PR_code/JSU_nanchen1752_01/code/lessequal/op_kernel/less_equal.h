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
    TBuf<TPosition::VECCALC> workBuf1;
    TBuf<TPosition::VECCALC> workBuf2;
    TBuf<TPosition::VECCALC> onesBuf;
    TBuf<TPosition::VECCALC> halfBuf;
    TBuf<TPosition::VECCALC> maskBuf;

    GlobalTensor<T> x1GM;
    GlobalTensor<T> x2GM;
    GlobalTensor<int8_t> yGM;

    int64_t blockLength_ = 0;
    int64_t ubLength_ = 0;
};

template <typename T>
__aicore__ inline void LessEqual<T>::Init(GM_ADDR x1, GM_ADDR x2, GM_ADDR y, const LessEqualTilingData* tilingData)
{
    const int64_t offset = GetBlockIdx() * tilingData->blockFactor;
    const int64_t remaining = tilingData->totalNum - offset;
    blockLength_ = remaining > tilingData->blockFactor ? tilingData->blockFactor : remaining;
    if (blockLength_ < 0) {
        blockLength_ = 0;
    }
    ubLength_ = tilingData->ubFactor;

    if (blockLength_ > 0) {
        x1GM.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x1) + offset, blockLength_);
        x2GM.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x2) + offset, blockLength_);
        yGM.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(y) + offset, blockLength_);
    }

    pipe.InitBuffer(inputQueueX1, BUFFER_NUM, ubLength_ * sizeof(T));
    pipe.InitBuffer(inputQueueX2, BUFFER_NUM, ubLength_ * sizeof(T));
    pipe.InitBuffer(outputQueueY, BUFFER_NUM, ubLength_ * sizeof(int8_t));
    pipe.InitBuffer(workBuf1, ubLength_ * sizeof(float));
    if constexpr (sizeof(T) == sizeof(half)) {
        pipe.InitBuffer(workBuf2, ubLength_ * sizeof(float));
    }
    pipe.InitBuffer(onesBuf, ubLength_ * sizeof(float));
    pipe.InitBuffer(halfBuf, ubLength_ * sizeof(half));
    pipe.InitBuffer(maskBuf, ((ubLength_ + 255) / 256) * 32);
}

template <typename T>
__aicore__ inline void LessEqual<T>::CopyIn(int64_t progress, int64_t currentNum)
{
    LocalTensor<T> x1Local = inputQueueX1.AllocTensor<T>();
    LocalTensor<T> x2Local = inputQueueX2.AllocTensor<T>();

    DataCopyExtParams params{1, static_cast<uint32_t>(currentNum * sizeof(T)), 0, 0, 0};
    DataCopyPadExtParams<T> padding{false, 0, 0, 0};

    DataCopyPad(x1Local, x1GM[progress], params, padding);
    DataCopyPad(x2Local, x2GM[progress], params, padding);

    inputQueueX1.EnQue(x1Local);
    inputQueueX2.EnQue(x2Local);
}

template <typename T>
__aicore__ inline void LessEqual<T>::Compute(int64_t currentNum)
{
    const int64_t calcNum = ((currentNum + 255) / 256) * 256;
    LocalTensor<T> x1Local = inputQueueX1.DeQue<T>();
    LocalTensor<T> x2Local = inputQueueX2.DeQue<T>();
    LocalTensor<int8_t> yLocal = outputQueueY.AllocTensor<int8_t>();

    LocalTensor<uint8_t> maskLocal = maskBuf.Get<uint8_t>();
    LocalTensor<float> onesLocal = onesBuf.Get<float>();
    LocalTensor<float> selF32 = workBuf1.Get<float>();
    LocalTensor<half> selF16 = halfBuf.Get<half>();

    AscendC::Duplicate(onesLocal, 1.0f, calcNum);

    if constexpr (sizeof(T) == sizeof(half)) {
        LocalTensor<float> x2F32 = workBuf2.Get<float>();
        AscendC::Cast(selF32, x1Local, RoundMode::CAST_NONE, calcNum);
        AscendC::Cast(x2F32, x2Local, RoundMode::CAST_NONE, calcNum);
        AscendC::Compare(maskLocal, selF32, x2F32, CMPMODE::LE, calcNum);
    } else {
        AscendC::Compare(maskLocal, x1Local, x2Local, CMPMODE::LE, calcNum);
    }

    AscendC::Select(selF32, maskLocal, onesLocal, 0.0f, SELMODE::VSEL_TENSOR_SCALAR_MODE, calcNum);
    AscendC::Cast(selF16, selF32, RoundMode::CAST_RINT, calcNum);
    AscendC::Cast(yLocal, selF16, RoundMode::CAST_RINT, calcNum);

    outputQueueY.EnQue(yLocal);
    inputQueueX1.FreeTensor(x1Local);
    inputQueueX2.FreeTensor(x2Local);
}

template <typename T>
__aicore__ inline void LessEqual<T>::CopyOut(int64_t progress, int64_t currentNum)
{
    LocalTensor<int8_t> yLocal = outputQueueY.DeQue<int8_t>();
    DataCopyExtParams params{1, static_cast<uint32_t>(currentNum * sizeof(int8_t)), 0, 0, 0};
    DataCopyPad(yGM[progress], yLocal, params);
    outputQueueY.FreeTensor(yLocal);
}

template <typename T>
__aicore__ inline void LessEqual<T>::Process()
{
    for (int64_t progress = 0; progress < blockLength_; progress += ubLength_) {
        const int64_t remaining = blockLength_ - progress;
        const int64_t currentNum = remaining < ubLength_ ? remaining : ubLength_;
        CopyIn(progress, currentNum);
        Compute(currentNum);
        CopyOut(progress, currentNum);
    }
}

} // namespace NsLessEqual
#endif // LESSEQUAL_H
