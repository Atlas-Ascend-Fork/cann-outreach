/*!
 * \file addcmul.h
 * \brief Addcmul 算子 kernel 类定义
 */

#ifndef ADDCMUL_H
#define ADDCMUL_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "addcmul_tiling_data.h"
#include "addcmul_tiling_key.h"

namespace NsAddcmul {

using namespace AscendC;

constexpr int32_t BUFFER_NUM = 2;

template <typename T>
class Addcmul {
public:
    __aicore__ inline Addcmul(){};

    __aicore__ inline void Init(GM_ADDR input, GM_ADDR x1, GM_ADDR x2, GM_ADDR y, const AddcmulTilingData* tilingData);
    __aicore__ inline void Process();

private:
    __aicore__ inline void CopyIn(int64_t progress, int64_t currentNum);
    __aicore__ inline void CopyOut(int64_t progress, int64_t currentNum);
    __aicore__ inline void Compute(int64_t currentNum);

private:
    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueueX;
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueueX1;
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueueX2;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outputQueueY;
    TBuf<QuePosition::VECCALC> productBuffer;
    TBuf<QuePosition::VECCALC> scratchBuffer;

    GlobalTensor<T> inputGMX;
    GlobalTensor<T> inputGMX1;
    GlobalTensor<T> inputGMX2;
    GlobalTensor<T> outputGMY;

    int64_t blockLength_ = 0;
    int64_t ubLength_ = 0;
    float value_ = 1.0f;
};

template <typename T>
__aicore__ inline void Addcmul<T>::Init(GM_ADDR input, GM_ADDR x1, GM_ADDR x2, GM_ADDR y, const AddcmulTilingData* tilingData)
{
    blockLength_ = 0;
    ubLength_ = 0;
    constexpr int64_t DATA_BLOCK_BYTES = 32;
    if (tilingData == nullptr || tilingData->totalNum <= 0 || tilingData->blockFactor <= 0 ||
        tilingData->ubFactor <= 0 || tilingData->ubFactor % (DATA_BLOCK_BYTES / sizeof(T)) != 0) {
        return;
    }
    // Validate the block index before multiplication, including malformed tiling input.
    if (static_cast<int64_t>(GetBlockIdx()) > (tilingData->totalNum - 1) / tilingData->blockFactor) {
        return;
    }
    const int64_t offset = static_cast<int64_t>(GetBlockIdx()) * tilingData->blockFactor;
    if (offset >= tilingData->totalNum) {
        return;
    }
    const int64_t remaining = tilingData->totalNum - offset;
    blockLength_ = remaining < tilingData->blockFactor ? remaining : tilingData->blockFactor;
    ubLength_ = tilingData->ubFactor;
    value_ = tilingData->value;
    inputGMX.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(input) + offset, blockLength_);
    inputGMX1.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x1) + offset, blockLength_);
    inputGMX2.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x2) + offset, blockLength_);
    outputGMY.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(y) + offset, blockLength_);
    pipe.InitBuffer(inputQueueX, BUFFER_NUM, ubLength_ * sizeof(T));
    pipe.InitBuffer(inputQueueX1, BUFFER_NUM, ubLength_ * sizeof(T));
    pipe.InitBuffer(inputQueueX2, BUFFER_NUM, ubLength_ * sizeof(T));
    pipe.InitBuffer(outputQueueY, BUFFER_NUM, ubLength_ * sizeof(T));
    pipe.InitBuffer(productBuffer, ubLength_ * sizeof(float));
    pipe.InitBuffer(scratchBuffer, ubLength_ * sizeof(float));
}

template <typename T>
__aicore__ inline void Addcmul<T>::CopyIn(int64_t progress, int64_t currentNum)
{
    LocalTensor<T> inputLocal = inputQueueX.AllocTensor<T>();
    LocalTensor<T> x1Local = inputQueueX1.AllocTensor<T>();
    LocalTensor<T> x2Local = inputQueueX2.AllocTensor<T>();
    DataCopyExtParams params{1, static_cast<uint32_t>(currentNum * sizeof(T)), 0, 0, 0};
    DataCopyPadExtParams<T> padding{true, 0, 0, static_cast<T>(0)};
    DataCopyPad(inputLocal, inputGMX[progress], params, padding);
    DataCopyPad(x1Local, inputGMX1[progress], params, padding);
    DataCopyPad(x2Local, inputGMX2[progress], params, padding);
    inputQueueX.EnQue(inputLocal);
    inputQueueX1.EnQue(x1Local);
    inputQueueX2.EnQue(x2Local);
}

template <typename T>
__aicore__ inline void Addcmul<T>::Compute(int64_t currentNum)
{
    LocalTensor<T> inputLocal = inputQueueX.DeQue<T>();
    LocalTensor<T> x1Local = inputQueueX1.DeQue<T>();
    LocalTensor<T> x2Local = inputQueueX2.DeQue<T>();
    LocalTensor<T> yLocal = outputQueueY.AllocTensor<T>();
    LocalTensor<float> product = productBuffer.Get<float>();
    LocalTensor<float> scratch = scratchBuffer.Get<float>();
    const uint32_t count = static_cast<uint32_t>(currentNum);
    Duplicate(scratch, value_, count);
    if constexpr (sizeof(T) == sizeof(half)) {
        Cast(product, x1Local, RoundMode::CAST_NONE, count);
        Mul(product, product, scratch, count);
        Cast(scratch, x2Local, RoundMode::CAST_NONE, count);
        Mul(product, product, scratch, count);
        Cast(scratch, inputLocal, RoundMode::CAST_NONE, count);
        Add(product, scratch, product, count);
        Cast(yLocal, product, RoundMode::CAST_RINT, count);
    } else {
        // Scale x1 first, including value == 0, before forming the product.
        Mul(product, x1Local, scratch, count);
        Mul(product, product, x2Local, count);
        Add(yLocal, inputLocal, product, count);
    }
    outputQueueY.EnQue(yLocal);
    inputQueueX.FreeTensor(inputLocal);
    inputQueueX1.FreeTensor(x1Local);
    inputQueueX2.FreeTensor(x2Local);
}

template <typename T>
__aicore__ inline void Addcmul<T>::CopyOut(int64_t progress, int64_t currentNum)
{
    LocalTensor<T> yLocal = outputQueueY.DeQue<T>();
    DataCopyExtParams params{1, static_cast<uint32_t>(currentNum * sizeof(T)), 0, 0, 0};
    DataCopyPad(outputGMY[progress], yLocal, params);
    outputQueueY.FreeTensor(yLocal);
}

template <typename T>
__aicore__ inline void Addcmul<T>::Process()
{
    if (ubLength_ <= 0 || blockLength_ <= 0) {
        return;
    }
    for (int64_t offset = 0; offset < blockLength_;) {
        const int64_t remaining = blockLength_ - offset;
        const int64_t currentNum = remaining < ubLength_ ? remaining : ubLength_;
        CopyIn(offset, currentNum);
        Compute(currentNum);
        CopyOut(offset, currentNum);
        offset += currentNum;
    }
}

} // namespace NsAddcmul
#endif // ADDCMUL_H
