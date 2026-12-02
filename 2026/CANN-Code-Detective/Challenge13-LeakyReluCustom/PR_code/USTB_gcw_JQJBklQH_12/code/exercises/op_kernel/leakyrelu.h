/*!
 * \file leakyrelu.h
 * \brief Leakyrelu 算子 kernel 类定义
 */

#ifndef LEAKYRELU_H
#define LEAKYRELU_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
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
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueueX;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outputQueueY;

    GlobalTensor<T> inputGMX;
    GlobalTensor<T> outputGMY;

    int64_t blockLength_ = 0;   // 本核实际处理的元素数量（尾核可能不足 blockFactor）
    int64_t ubLength_ = 0;      // 每次 UB 循环处理的元素数量
    T negativeSlope_ = static_cast<T>(0);  // 负半轴斜率，由 tilingData 下发
};

// 多核切分：本核处理 [GetBlockIdx() * blockFactor, 本核起点 + blockLength_) 区间，
// 尾部空闲核（起点超过 totalNum）不处理任何数据
template <typename T>
__aicore__ inline void Leakyrelu<T>::Init(GM_ADDR x, GM_ADDR y, const LeakyreluTilingData* tilingData)
{
    const int64_t coreOffset = GetBlockIdx() * tilingData->blockFactor;
    int64_t coreLength = tilingData->totalNum - coreOffset;
    if (coreLength > tilingData->blockFactor) {
        coreLength = tilingData->blockFactor;
    }
    this->blockLength_ = (coreLength > 0) ? coreLength : 0;
    this->ubLength_ = tilingData->ubFactor;
    this->negativeSlope_ = static_cast<T>(tilingData->negativeSlope);

    inputGMX.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x) + coreOffset, this->blockLength_);
    outputGMY.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(y) + coreOffset, this->blockLength_);
    // 输入/输出两条队列各分配 BUFFER_NUM 块，每块可容纳 ubLength_ 个元素
    pipe.InitBuffer(inputQueueX, BUFFER_NUM, this->ubLength_ * sizeof(T));
    pipe.InitBuffer(outputQueueY, BUFFER_NUM, this->ubLength_ * sizeof(T));
}

template <typename T>
__aicore__ inline void Leakyrelu<T>::CopyIn(int64_t progress, int64_t currentNum)
{
    LocalTensor<T> xLocal = inputQueueX.AllocTensor<T>();
    DataCopy(xLocal, inputGMX[progress], currentNum);
    inputQueueX.EnQue<T>(xLocal);
}

template <typename T>
__aicore__ inline void Leakyrelu<T>::Compute(int64_t currentNum)
{
    LocalTensor<T> xLocal = inputQueueX.DeQue<T>();
    LocalTensor<T> yLocal = outputQueueY.AllocTensor<T>();
    // y = max(x, 0) + negative_slope * min(x, 0)
    LeakyRelu(yLocal, xLocal, this->negativeSlope_, static_cast<int32_t>(currentNum));
    outputQueueY.EnQue<T>(yLocal);
    inputQueueX.FreeTensor(xLocal);
}

template <typename T>
__aicore__ inline void Leakyrelu<T>::CopyOut(int64_t progress, int64_t currentNum)
{
    LocalTensor<T> yLocal = outputQueueY.DeQue<T>();
    DataCopy(outputGMY[progress], yLocal, currentNum);
    outputQueueY.FreeTensor<T>(yLocal);
}

template <typename T>
__aicore__ inline void Leakyrelu<T>::Process()
{
    if (this->blockLength_ <= 0) {
        return;  // 空闲核
    }
    int64_t progress = 0;
    while (progress < this->blockLength_) {
        const int64_t currentNum = (this->ubLength_ < this->blockLength_ - progress)
            ? this->ubLength_
            : this->blockLength_ - progress;
        CopyIn(progress, currentNum);
        Compute(currentNum);
        CopyOut(progress, currentNum);
        progress += currentNum;
    }
}

} // namespace NsLeakyrelu
#endif // LEAKYRELU_H
