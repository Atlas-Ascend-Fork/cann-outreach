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
    TQue<QuePosition::VECIN, BUFFER_NUM> inQueueInput;
    TQue<QuePosition::VECIN, BUFFER_NUM> inQueueX1;
    TQue<QuePosition::VECIN, BUFFER_NUM> inQueueX2;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outQueueY;

    GlobalTensor<T> inputGm;
    GlobalTensor<T> x1Gm;
    GlobalTensor<T> x2Gm;
    GlobalTensor<T> yGm;

    int64_t blockLength_ = 0;
    int64_t ubLength_ = 0;
    int64_t tileNum_ = 0;
    int64_t tailLength_ = 0;
    float value_ = ADDCMUL_DEFAULT_VALUE;
};

template <typename T>
__aicore__ inline void Addcmul<T>::Init(GM_ADDR input, GM_ADDR x1, GM_ADDR x2, GM_ADDR y,
                                        const AddcmulTilingData* tilingData)
{
    ASSERT(AscendC::GetBlockNum() != 0 && "block dim can not be zero!");
    int64_t blockIdx = static_cast<int64_t>(AscendC::GetBlockIdx());
    int64_t globalOffset = blockIdx * tilingData->blockFactor;

    if (globalOffset >= tilingData->totalNum) {
        blockLength_ = 0;
    } else {
        int64_t remain = tilingData->totalNum - globalOffset;
        blockLength_ = (remain > tilingData->blockFactor) ? tilingData->blockFactor : remain;
    }

    ubLength_ = tilingData->ubFactor;
    if (ubLength_ <= 0 || blockLength_ <= 0) {
        tileNum_ = 0;
        tailLength_ = 0;
        return;
    }
    tileNum_ = (blockLength_ + ubLength_ - 1) / ubLength_;
    tailLength_ = blockLength_ - ubLength_ * (tileNum_ - 1);

    // value 有效性判定：Host Tiling 写 valueTag 后才使用真实属性值；
    // CPU kernel UT 直接构造 TilingData 不写 tag，退回默认值，
    // 避免 GmAlloc 未初始化内存被当作 value 使用。
    if (tilingData->valueTag == static_cast<int64_t>(ADDCMUL_VALUE_TAG)) {
        value_ = tilingData->value;
    } else {
        value_ = ADDCMUL_DEFAULT_VALUE;
    }

    inputGm.SetGlobalBuffer((__gm__ T*)input + globalOffset, blockLength_);
    x1Gm.SetGlobalBuffer((__gm__ T*)x1 + globalOffset, blockLength_);
    x2Gm.SetGlobalBuffer((__gm__ T*)x2 + globalOffset, blockLength_);
    yGm.SetGlobalBuffer((__gm__ T*)y + globalOffset, blockLength_);

    // InitBuffer 长度按 32B 上取整，满足 DataCopy/DataCopyPad 对齐约定
    int64_t alignedBufSize = (ubLength_ * static_cast<int64_t>(sizeof(T)) + 31) / 32 * 32;
    pipe.InitBuffer(inQueueInput, BUFFER_NUM, alignedBufSize);
    pipe.InitBuffer(inQueueX1, BUFFER_NUM, alignedBufSize);
    pipe.InitBuffer(inQueueX2, BUFFER_NUM, alignedBufSize);
    pipe.InitBuffer(outQueueY, BUFFER_NUM, alignedBufSize);
}

template <typename T>
__aicore__ inline void Addcmul<T>::CopyIn(int64_t progress, int64_t currentNum)
{
    LocalTensor<T> inputLocal = inQueueInput.AllocTensor<T>();
    LocalTensor<T> x1Local = inQueueX1.AllocTensor<T>();
    LocalTensor<T> x2Local = inQueueX2.AllocTensor<T>();

    const bool aligned = ((currentNum * static_cast<int64_t>(sizeof(T))) % 32 == 0);
    if (aligned) {
        DataCopy(inputLocal, inputGm[progress * ubLength_], currentNum);
        DataCopy(x1Local, x1Gm[progress * ubLength_], currentNum);
        DataCopy(x2Local, x2Gm[progress * ubLength_], currentNum);
    } else {
        DataCopyExtParams copyParams{1, static_cast<uint32_t>(currentNum * sizeof(T)), 0, 0, 0};
        DataCopyPadExtParams<T> padParams{false, 0, 0, 0};
        DataCopyPad(inputLocal, inputGm[progress * ubLength_], copyParams, padParams);
        DataCopyPad(x1Local, x1Gm[progress * ubLength_], copyParams, padParams);
        DataCopyPad(x2Local, x2Gm[progress * ubLength_], copyParams, padParams);
    }

    inQueueInput.EnQue(inputLocal);
    inQueueX1.EnQue(x1Local);
    inQueueX2.EnQue(x2Local);
}

template <typename T>
__aicore__ inline void Addcmul<T>::Compute(int64_t currentNum)
{
    LocalTensor<T> inputLocal = inQueueInput.DeQue<T>();
    LocalTensor<T> x1Local = inQueueX1.DeQue<T>();
    LocalTensor<T> x2Local = inQueueX2.DeQue<T>();
    LocalTensor<T> yLocal = outQueueY.AllocTensor<T>();

    // y = input + value * (x1 * x2)
    Mul(x1Local, x1Local, x2Local, currentNum);
    Muls(x1Local, x1Local, static_cast<T>(value_), currentNum);
    Add(yLocal, x1Local, inputLocal, currentNum);

    outQueueY.EnQue<T>(yLocal);
    inQueueInput.FreeTensor(inputLocal);
    inQueueX1.FreeTensor(x1Local);
    inQueueX2.FreeTensor(x2Local);
}

template <typename T>
__aicore__ inline void Addcmul<T>::CopyOut(int64_t progress, int64_t currentNum)
{
    LocalTensor<T> yLocal = outQueueY.DeQue<T>();

    const bool aligned = ((currentNum * static_cast<int64_t>(sizeof(T))) % 32 == 0);
    if (aligned) {
        DataCopy(yGm[progress * ubLength_], yLocal, currentNum);
    } else {
        DataCopyExtParams copyParams{1, static_cast<uint32_t>(currentNum * sizeof(T)), 0, 0, 0};
        DataCopyPad(yGm[progress * ubLength_], yLocal, copyParams);
    }
    outQueueY.FreeTensor(yLocal);
}

template <typename T>
__aicore__ inline void Addcmul<T>::Process()
{
    if (tileNum_ <= 0 || blockLength_ <= 0) {
        return;
    }
    for (int64_t i = 0; i < tileNum_ - 1; i++) {
        CopyIn(i, ubLength_);
        Compute(ubLength_);
        CopyOut(i, ubLength_);
    }
    CopyIn(tileNum_ - 1, tailLength_);
    Compute(tailLength_);
    CopyOut(tileNum_ - 1, tailLength_);
}

} // namespace NsAddcmul
#endif // ADDCMUL_H