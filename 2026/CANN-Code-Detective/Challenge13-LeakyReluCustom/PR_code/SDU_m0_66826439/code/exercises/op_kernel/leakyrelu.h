/*!
 * \file leakyrelu.h
 * \brief Leakyrelu 算子 kernel 类定义
 */

#ifndef LEAKYRELU_H
#define LEAKYRELU_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include <type_traits>
#include "leakyrelu_tiling_data.h"
#include "leakyrelu_tiling_key.h"

namespace NsLeakyrelu {

using namespace AscendC;

constexpr int32_t BUFFER_NUM = 2;

template <typename T>
class Leakyrelu {
public:
    __aicore__ inline Leakyrelu(){};

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, const LeakyreluTilingData* tilingData);
    __aicore__ inline void Process();

private:
    __aicore__ inline void CopyIn(int64_t progress, int64_t currentNum);
    __aicore__ inline void CopyOut(int64_t progress, int64_t currentNum);
    __aicore__ inline void Compute(int64_t currentNum);

private:
    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueue;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outputQueueY;

    GlobalTensor<T> inputGM;
    GlobalTensor<T> outputGMY;

    TBuf<QuePosition::VECCALC> tmpBuf;
    TBuf<QuePosition::VECCALC> tmpBuf2;

    int64_t totalNum_ = 0;    // 总元素数量
    int64_t blockLength_ = 0; // 每核处理的元素数量
    int64_t ubLength_ = 0;    // 每次 UB 循环处理的元素数量
    int64_t coreLength_ = 0;  // 本核实际处理的元素数量（最后一核可能不满）
    float scalar_ = 0.01f;  // 属性 negative_slope
};

template <typename T>
__aicore__ inline void Leakyrelu<T>::Init(GM_ADDR x, GM_ADDR y, const LeakyreluTilingData* tilingData)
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
    inputGM.SetGlobalBuffer((__gm__ T*)x + offset, this->blockLength_);
    outputGMY.SetGlobalBuffer((__gm__ T*)y + offset, this->blockLength_);
    pipe.InitBuffer(inputQueue, BUFFER_NUM, this->ubLength_ * sizeof(T));
    pipe.InitBuffer(outputQueueY, BUFFER_NUM, this->ubLength_ * sizeof(T));
    pipe.InitBuffer(tmpBuf, this->ubLength_ * sizeof(T));
    pipe.InitBuffer(tmpBuf2, this->ubLength_ * sizeof(T));
}

template <typename T>
__aicore__ inline void Leakyrelu<T>::CopyIn(int64_t progress, int64_t currentNum)
{
    // 使用 DataCopyPad 支持非 32B 对齐的尾块长度（普通 DataCopy 会静默截断到块边界）
    DataCopyExtParams copyParams(1, static_cast<uint32_t>(currentNum * sizeof(T)), 0, 0, 0);
    DataCopyPadExtParams<T> padParams(false, 0, 0, static_cast<T>(0));
    LocalTensor<T> xLocal = inputQueue.AllocTensor<T>();
    DataCopyPad(xLocal, inputGM[progress * this->ubLength_], copyParams, padParams);
    inputQueue.EnQue(xLocal);
}

template <typename T>
__aicore__ inline void Leakyrelu<T>::Compute(int64_t currentNum)
{
    LocalTensor<T> xLocal = inputQueue.DeQue<T>();
    LocalTensor<T> yLocal = outputQueueY.AllocTensor<T>();
    LocalTensor<T> tLocal = tmpBuf.Get<T>();
    LocalTensor<T> t2Local = tmpBuf2.Get<T>();
    // y = max(x, 0) + slope * min(x, 0)：两项中必有一项精确为 0，仅 Muls 引入一次舍入，
    // 避免 x - (1-slope)*x 这类相近数相减带来的抵消误差（fp16 下尤其明显）
    AscendC::Mins(tLocal, xLocal, static_cast<T>(0), currentNum);
    AscendC::Muls(tLocal, tLocal, static_cast<T>(this->scalar_), currentNum);
    AscendC::Relu(t2Local, xLocal, currentNum);
    AscendC::Add(yLocal, t2Local, tLocal, currentNum);
    outputQueueY.EnQue<T>(yLocal);
    inputQueue.FreeTensor(xLocal);
}

template <typename T>
__aicore__ inline void Leakyrelu<T>::CopyOut(int64_t progress, int64_t currentNum)
{
    LocalTensor<T> yLocal = outputQueueY.DeQue<T>();
    DataCopyExtParams outParams(1, static_cast<uint32_t>(currentNum * sizeof(T)), 0, 0, 0);
    DataCopyPad(outputGMY[progress * this->ubLength_], yLocal, outParams);
    outputQueueY.FreeTensor(yLocal);
}

template <typename T>
__aicore__ inline void Leakyrelu<T>::Process()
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

} // namespace NsLeakyrelu
#endif // LEAKYRELU_H
