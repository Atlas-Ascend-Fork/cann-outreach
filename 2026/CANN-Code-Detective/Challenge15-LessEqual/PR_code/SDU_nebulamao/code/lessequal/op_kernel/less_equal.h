/*!
 * \file less_equal.h
 * \brief LessEqual 算子 kernel 类定义
 */

#ifndef LESSEQUAL_H
#define LESSEQUAL_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include <type_traits>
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

    GlobalTensor<T> inputGMX1;
    GlobalTensor<T> inputGMX2;
    GlobalTensor<uint8_t> outputGMY;

    TBuf<QuePosition::VECCALC> maskBuf;
    TBuf<QuePosition::VECCALC> trueBuf;
    TBuf<QuePosition::VECCALC> falseBuf;
    TBuf<QuePosition::VECCALC> selBuf;
    TBuf<QuePosition::VECCALC> halfBuf;

    int64_t totalNum_ = 0;    // 总元素数量
    int64_t blockLength_ = 0; // 每核处理的元素数量
    int64_t ubLength_ = 0;    // 每次 UB 循环处理的元素数量
    int64_t coreLength_ = 0;  // 本核实际处理的元素数量（最后一核可能不满）
};

template <typename T>
__aicore__ inline void LessEqual<T>::Init(GM_ADDR x1, GM_ADDR x2, GM_ADDR y, const LessEqualTilingData* tilingData)
{
    this->totalNum_ = tilingData->totalNum;
    this->blockLength_ = tilingData->blockFactor;
    this->ubLength_ = tilingData->ubFactor;
    int64_t blockIdx = static_cast<int64_t>(GetBlockIdx());
    int64_t offset = blockIdx * this->blockLength_;
    int64_t remain = this->totalNum_ - offset;
    this->coreLength_ = remain > 0 ? (remain < this->blockLength_ ? remain : this->blockLength_) : 0;
    if (this->coreLength_ <= 0) {
        return;
    }
    inputGMX1.SetGlobalBuffer((__gm__ T*)x1 + offset, this->blockLength_);
    inputGMX2.SetGlobalBuffer((__gm__ T*)x2 + offset, this->blockLength_);
    outputGMY.SetGlobalBuffer((__gm__ uint8_t*)y + offset, this->blockLength_);
    pipe.InitBuffer(inputQueueX1, BUFFER_NUM, this->ubLength_ * sizeof(T));
    pipe.InitBuffer(inputQueueX2, BUFFER_NUM, this->ubLength_ * sizeof(T));
    pipe.InitBuffer(outputQueueY, BUFFER_NUM, ((this->ubLength_ + 31) / 32 * 32));
    int64_t maskBytes = (this->ubLength_ + 31) / 32 * 32;
    pipe.InitBuffer(maskBuf, maskBytes);
    pipe.InitBuffer(trueBuf, this->ubLength_ * sizeof(T));
    pipe.InitBuffer(falseBuf, this->ubLength_ * sizeof(T));
    pipe.InitBuffer(selBuf, this->ubLength_ * sizeof(T));
    pipe.InitBuffer(halfBuf, this->ubLength_ * sizeof(half));
}

template <typename T>
__aicore__ inline void LessEqual<T>::CopyIn(int64_t progress, int64_t currentNum)
{
    // 使用 DataCopyPad 支持非 32B 对齐的尾块长度（普通 DataCopy 会静默截断到块边界）
    DataCopyExtParams copyParams(1, static_cast<uint32_t>(currentNum * sizeof(T)), 0, 0, 0);
    DataCopyPadExtParams<T> padParams(false, 0, 0, static_cast<T>(0));
    LocalTensor<T> x1Local = inputQueueX1.AllocTensor<T>();
    DataCopyPad(x1Local, inputGMX1[progress * this->ubLength_], copyParams, padParams);
    inputQueueX1.EnQue(x1Local);
    LocalTensor<T> x2Local = inputQueueX2.AllocTensor<T>();
    DataCopyPad(x2Local, inputGMX2[progress * this->ubLength_], copyParams, padParams);
    inputQueueX2.EnQue(x2Local);
}

template <typename T>
__aicore__ inline void LessEqual<T>::Compute(int64_t currentNum)
{
    LocalTensor<T> x1Local = inputQueueX1.DeQue<T>();
    LocalTensor<T> x2Local = inputQueueX2.DeQue<T>();
    LocalTensor<uint8_t> yLocal = outputQueueY.AllocTensor<uint8_t>();
    LocalTensor<uint8_t> maskLocal = maskBuf.Get<uint8_t>();
    LocalTensor<T> trueLocal = trueBuf.Get<T>();
    LocalTensor<T> falseLocal = falseBuf.Get<T>();
    LocalTensor<T> selLocal = selBuf.Get<T>();
    // Compare/Select 对非整 repeat 的尾块不可靠：计算长度向上取整到完整 repeat，只拷出 currentNum
    constexpr int64_t REPEAT_ELEMS = (sizeof(T) == 2) ? 128 : 64;
    int64_t calcNum = (currentNum + REPEAT_ELEMS - 1) / REPEAT_ELEMS * REPEAT_ELEMS;
    if (calcNum > this->ubLength_) {
        calcNum = this->ubLength_;
    }
    // 先在 T 类型里得到 1.0 / 0.0，再转成 bool(uint8)
    AscendC::Compare(maskLocal, x1Local, x2Local, CMPMODE::LE, calcNum);
    AscendC::Duplicate(trueLocal, static_cast<T>(1), calcNum);
    AscendC::Duplicate(falseLocal, static_cast<T>(0), calcNum);
    AscendC::Select(selLocal, maskLocal, trueLocal, falseLocal, SELMODE::VSEL_TENSOR_TENSOR_MODE, calcNum);
    if constexpr (std::is_same<T, float>::value) {
        LocalTensor<half> halfLocal = halfBuf.Get<half>();
        AscendC::Cast(halfLocal, selLocal, RoundMode::CAST_NONE, calcNum);
        AscendC::Cast(yLocal, halfLocal, RoundMode::CAST_NONE, calcNum);
    } else {
        AscendC::Cast(yLocal, selLocal, RoundMode::CAST_NONE, calcNum);
    }
    outputQueueY.EnQue<uint8_t>(yLocal);
    inputQueueX1.FreeTensor(x1Local);
    inputQueueX2.FreeTensor(x2Local);
}

template <typename T>
__aicore__ inline void LessEqual<T>::CopyOut(int64_t progress, int64_t currentNum)
{
    LocalTensor<uint8_t> yLocal = outputQueueY.DeQue<uint8_t>();
    DataCopyExtParams outParams(1, static_cast<uint32_t>(currentNum * sizeof(uint8_t)), 0, 0, 0);
    DataCopyPad(outputGMY[progress * this->ubLength_], yLocal, outParams);
    outputQueueY.FreeTensor(yLocal);
}

template <typename T>
__aicore__ inline void LessEqual<T>::Process()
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

} // namespace NsLessEqual
#endif // LESSEQUAL_H
