/*!
 * \file relu.h
 * \brief Relu 算子 kernel 类定义
 */
 
#ifndef RELU_H
#define RELU_H
 
#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "relu_tiling_data.h"
#include "relu_tiling_key.h"
 
namespace NsRelu {
 
using namespace AscendC;
 
constexpr int32_t BUFFER_NUM = 2;
 
template <typename T>
class Relu {
public:
    __aicore__ inline Relu() {}
 
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, const ReluTilingData* tilingData);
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
 
    int64_t blockLength_ = 0;  // 当前核实际处理的元素数
    int64_t ubLength_ = 0;     // 单次 UB 循环的元素数
    int64_t totalNum_ = 0;     // 总元素数
};
 
// ---------------------------------------------------------------------------
// Init：按 blockFactor 做多核切分，绑定 GM 并初始化 UB 双缓冲队列
// ---------------------------------------------------------------------------
template <typename T>
__aicore__ inline void Relu<T>::Init(GM_ADDR x, GM_ADDR y, const ReluTilingData* tilingData)
{
    totalNum_ = tilingData->totalNum;
    ubLength_ = tilingData->ubFactor;
    if (ubLength_ <= 0) {
        ubLength_ = 1;
    }
 
    const int64_t blockFactor = tilingData->blockFactor;
    const int64_t coreOffset = static_cast<int64_t>(GetBlockIdx()) * blockFactor;
    const int64_t remain = (coreOffset < totalNum_) ? (totalNum_ - coreOffset) : 0;
    blockLength_ = (remain < blockFactor) ? remain : blockFactor;
 
    inputGMX.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x) + coreOffset, blockLength_);
    outputGMY.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(y) + coreOffset, blockLength_);
 
    pipe.InitBuffer(inputQueueX, BUFFER_NUM, ubLength_ * sizeof(T));
    pipe.InitBuffer(outputQueueY, BUFFER_NUM, ubLength_ * sizeof(T));
}
 
// ---------------------------------------------------------------------------
// CopyIn：搬入当前 tile；32B 对齐时用 DataCopy，尾块用 DataCopyPad
// ---------------------------------------------------------------------------
template <typename T>
__aicore__ inline void Relu<T>::CopyIn(int64_t progress, int64_t currentNum)
{
    LocalTensor<T> xLocal = inputQueueX.template AllocTensor<T>();
    const int64_t offset = progress * ubLength_;
    const int64_t byteNum = currentNum * static_cast<int64_t>(sizeof(T));
    if (byteNum % 32 == 0 && (offset * static_cast<int64_t>(sizeof(T))) % 32 == 0) {
        DataCopy(xLocal, inputGMX[offset], static_cast<uint32_t>(currentNum));
    } else {
        DataCopyExtParams copyParams{1, static_cast<uint32_t>(byteNum), 0, 0, 0};
        DataCopyPadExtParams<T> padParams{false, 0, 0, static_cast<T>(0)};
        DataCopyPad(xLocal, inputGMX[offset], copyParams, padParams);
    }
    inputQueueX.EnQue(xLocal);
}
 
// ---------------------------------------------------------------------------
// Compute：y = max(x, 0)；计算长度向上对齐到 32B，多余部分留在 UB 内不影响输出
// ---------------------------------------------------------------------------
template <typename T>
__aicore__ inline void Relu<T>::Compute(int64_t currentNum)
{
    LocalTensor<T> xLocal = inputQueueX.template DeQue<T>();
    LocalTensor<T> yLocal = outputQueueY.template AllocTensor<T>();
    constexpr int64_t alignElems = 32 / static_cast<int64_t>(sizeof(T));
    int64_t alignedNum = (currentNum + alignElems - 1) / alignElems * alignElems;
    if (alignedNum > ubLength_) {
        alignedNum = ubLength_;
    }
    AscendC::Relu(yLocal, xLocal, static_cast<uint32_t>(alignedNum));
    outputQueueY.template EnQue<T>(yLocal);
    inputQueueX.FreeTensor(xLocal);
}
 
// ---------------------------------------------------------------------------
// CopyOut：只回拷有效元素，尾块走 DataCopyPad
// ---------------------------------------------------------------------------
template <typename T>
__aicore__ inline void Relu<T>::CopyOut(int64_t progress, int64_t currentNum)
{
    LocalTensor<T> yLocal = outputQueueY.template DeQue<T>();
    const int64_t offset = progress * ubLength_;
    const int64_t byteNum = currentNum * static_cast<int64_t>(sizeof(T));
    if (byteNum % 32 == 0 && (offset * static_cast<int64_t>(sizeof(T))) % 32 == 0) {
        DataCopy(outputGMY[offset], yLocal, static_cast<uint32_t>(currentNum));
    } else {
        DataCopyExtParams copyParams{1, static_cast<uint32_t>(byteNum), 0, 0, 0};
        DataCopyPad(outputGMY[offset], yLocal, copyParams);
    }
    outputQueueY.FreeTensor(yLocal);
}
 
// ---------------------------------------------------------------------------
// Process：按 ubLength_ 切块循环，CopyIn -> Compute -> CopyOut
// ---------------------------------------------------------------------------
template <typename T>
__aicore__ inline void Relu<T>::Process()
{
    if (blockLength_ <= 0) {
        return;
    }
    const int64_t loopCount = (blockLength_ + ubLength_ - 1) / ubLength_;
    for (int64_t progress = 0; progress < loopCount; ++progress) {
        int64_t currentNum = blockLength_ - progress * ubLength_;
        if (currentNum > ubLength_) {
            currentNum = ubLength_;
        }
        CopyIn(progress, currentNum);
        Compute(currentNum);
        CopyOut(progress, currentNum);
    }
}
 
} // namespace NsRelu
#endif // RELU_H