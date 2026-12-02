/*!
 * \file addcmul.h
 * \brief Addcmul 算子 kernel 类定义
 */

#ifndef ADDCMUL_H
#define ADDCMUL_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include <type_traits>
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

    GlobalTensor<T> inputGMX;
    GlobalTensor<T> inputGMX1;
    GlobalTensor<T> inputGMX2;
    GlobalTensor<T> outputGMY;

    TBuf<QuePosition::VECCALC> tmpBuf;

    int64_t totalNum_ = 0;    // 总元素数量
    int64_t blockLength_ = 0; // 每核处理的元素数量
    int64_t ubLength_ = 0;    // 每次 UB 循环处理的元素数量
    int64_t coreLength_ = 0;  // 本核实际处理的元素数量（最后一核可能不满）
    float scalar_ = 1.0f;  // 属性 value
};

template <typename T>
__aicore__ inline void Addcmul<T>::Init(GM_ADDR input, GM_ADDR x1, GM_ADDR x2, GM_ADDR y, const AddcmulTilingData* tilingData)
{
    this->totalNum_ = tilingData->totalNum;
    this->blockLength_ = tilingData->blockFactor;
    this->ubLength_ = tilingData->ubFactor;
    this->scalar_ = tilingData->scalar;
    int64_t blockIdx = static_cast<int64_t>(GetBlockIdx());
    int64_t offset = blockIdx * this->blockLength_;
    int64_t remain = this->totalNum_ - offset;
    this->coreLength_ = remain > 0 ? (remain < this->blockLength_ ? remain : this->blockLength_) : 0;
    if (this->coreLength_ <= 0) {
        return;
    }
    inputGMX.SetGlobalBuffer((__gm__ T*)input + offset, this->blockLength_);
    inputGMX1.SetGlobalBuffer((__gm__ T*)x1 + offset, this->blockLength_);
    inputGMX2.SetGlobalBuffer((__gm__ T*)x2 + offset, this->blockLength_);
    outputGMY.SetGlobalBuffer((__gm__ T*)y + offset, this->blockLength_);
    pipe.InitBuffer(inputQueueX, BUFFER_NUM, this->ubLength_ * sizeof(T));
    pipe.InitBuffer(inputQueueX1, BUFFER_NUM, this->ubLength_ * sizeof(T));
    pipe.InitBuffer(inputQueueX2, BUFFER_NUM, this->ubLength_ * sizeof(T));
    pipe.InitBuffer(outputQueueY, BUFFER_NUM, this->ubLength_ * sizeof(T));
    pipe.InitBuffer(tmpBuf, this->ubLength_ * sizeof(T));
}

template <typename T>
__aicore__ inline void Addcmul<T>::CopyIn(int64_t progress, int64_t currentNum)
{
    // 使用 DataCopyPad 支持非 32B 对齐的尾块长度（普通 DataCopy 会静默截断到块边界）
    DataCopyExtParams copyParams(1, static_cast<uint32_t>(currentNum * sizeof(T)), 0, 0, 0);
    DataCopyPadExtParams<T> padParams(false, 0, 0, static_cast<T>(0));
    LocalTensor<T> inputLocal = inputQueueX.AllocTensor<T>();
    DataCopyPad(inputLocal, inputGMX[progress * this->ubLength_], copyParams, padParams);
    inputQueueX.EnQue(inputLocal);
    LocalTensor<T> x1Local = inputQueueX1.AllocTensor<T>();
    DataCopyPad(x1Local, inputGMX1[progress * this->ubLength_], copyParams, padParams);
    inputQueueX1.EnQue(x1Local);
    LocalTensor<T> x2Local = inputQueueX2.AllocTensor<T>();
    DataCopyPad(x2Local, inputGMX2[progress * this->ubLength_], copyParams, padParams);
    inputQueueX2.EnQue(x2Local);
}

template <typename T>
__aicore__ inline void Addcmul<T>::Compute(int64_t currentNum)
{
    LocalTensor<T> inputLocal = inputQueueX.DeQue<T>();
    LocalTensor<T> x1Local = inputQueueX1.DeQue<T>();
    LocalTensor<T> x2Local = inputQueueX2.DeQue<T>();
    LocalTensor<T> yLocal = outputQueueY.AllocTensor<T>();
    LocalTensor<T> tLocal = tmpBuf.Get<T>();
    // y = input + value * x1 * x2
    AscendC::Mul(tLocal, x1Local, x2Local, currentNum);
    AscendC::Muls(tLocal, tLocal, static_cast<T>(this->scalar_), currentNum);
    AscendC::Add(yLocal, inputLocal, tLocal, currentNum);
    outputQueueY.EnQue<T>(yLocal);
    inputQueueX.FreeTensor(inputLocal);
    inputQueueX1.FreeTensor(x1Local);
    inputQueueX2.FreeTensor(x2Local);
}

template <typename T>
__aicore__ inline void Addcmul<T>::CopyOut(int64_t progress, int64_t currentNum)
{
    LocalTensor<T> yLocal = outputQueueY.DeQue<T>();
    DataCopyExtParams outParams(1, static_cast<uint32_t>(currentNum * sizeof(T)), 0, 0, 0);
    DataCopyPad(outputGMY[progress * this->ubLength_], yLocal, outParams);
    outputQueueY.FreeTensor(yLocal);
}

template <typename T>
__aicore__ inline void Addcmul<T>::Process()
{
    if (this->coreLength_ <= 0) {
        return;
    }
    int64_t loopCount = (this->coreLength_ + this->ubLength_ - 1) / this->ubLength_;
    for (int64_t i = 0; i < loopCount; ++i) {
        int64_t currentNum = this->coreLength_ - i * this->ubLength_;
        if (currentNum > this->ubLength_) {
            currentNum = this->ubLength_;
        }
        CopyIn(i, currentNum);
        Compute(currentNum);
        CopyOut(i, currentNum);
    }
}

} // namespace NsAddcmul
#endif // ADDCMUL_H
