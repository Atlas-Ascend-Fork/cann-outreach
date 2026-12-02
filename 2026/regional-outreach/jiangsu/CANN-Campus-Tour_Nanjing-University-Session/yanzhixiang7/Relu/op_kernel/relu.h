/*!
 * \file relu.h
 * \brief Relu算子Kernel实现，实现向量逐元素非线性激活 y = max(x, 0)
 *
 * 实现要点：
 * - 多核切分：host侧通过tilingData->blockFactor将总数据量按AI Core均分，
 *   本文件Init中按 GetBlockIdx()（从0开始）定位本核数据段；
 * - 核内流水：GM -> UB(DataCopyPad) -> 向量计算(AscendC::Max) -> GM 的三级流水，
 *   输入/输出各使用BUFFER_NUM级双缓冲队列；
 * - Relu计算：预分配一个填充0的UB向量zeroLocal，计算阶段用
 *   AscendC::Max(y, x, zeroLocal, len) 实现 y = max(x, 0)，避免额外的比较指令；
 * - 边界处理：最后一块数据长度可能不足ubLength（也不保证对齐向量单元），
 *   统一用DataCopyPad按实际字节数搬运、按实际元素数计算，保证任意shape正确。
 */
#ifndef RELU_H
#define RELU_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "relu_tiling_data.h"
#include "relu_tiling_key.h"

namespace NsRelu {

using namespace AscendC;

// 输入/输出队列级数（双缓冲）
constexpr int32_t BUFFER_NUM = 2;

template <typename T>
class Relu {
public:
    __aicore__ inline Relu(){};

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, const ReluTilingData* tilingData);
    __aicore__ inline void Process();

private:
    __aicore__ inline void CopyIn(int64_t progress, int64_t currentNum);
    __aicore__ inline void Compute(int64_t currentNum);
    __aicore__ inline void CopyOut(int64_t progress, int64_t currentNum);

private:
    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueue;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outputQueue;

    GlobalTensor<T> inputGM;
    GlobalTensor<T> outputGM;
    // Relu计算用的全0向量（Init中分配并填充，全程只读）
    LocalTensor<T> zeroLocal;

    // 本核负责的数据段长度（元素数）
    int64_t blockLength_ = 0;
    // 单次迭代处理的数据长度（元素数）
    int64_t ubLength_ = 0;
};

template <typename T>
__aicore__ inline void Relu<T>::Init(GM_ADDR x, GM_ADDR y, const ReluTilingData* tilingData)
{
    // AI Core编号从0开始：本核数据段起点为 blockFactor * idx，
    // 长度取 min(blockFactor, 剩余元素数)，保证总数据量不被整除时也不越界
    int64_t offset = tilingData->blockFactor * AscendC::GetBlockIdx();
    int64_t remainderLength = tilingData->totalNum - offset;
    blockLength_ = (remainderLength > tilingData->blockFactor) ? tilingData->blockFactor : remainderLength;
    ubLength_ = tilingData->ubFactor;

    inputGM.SetGlobalBuffer((__gm__ T*)x + offset, blockLength_);
    outputGM.SetGlobalBuffer((__gm__ T*)y + offset, blockLength_);

    pipe.InitBuffer(inputQueue, BUFFER_NUM, ubLength_ * sizeof(T));
    pipe.InitBuffer(outputQueue, BUFFER_NUM, ubLength_ * sizeof(T));

    // 预分配并填充全0向量，用于 Relu: y = max(x, 0)
    zeroLocal = pipe.GetLocalMem<T>(ubLength_);
    AscendC::Fill(zeroLocal, static_cast<T>(0), ubLength_);
}

template <typename T>
__aicore__ inline void Relu<T>::CopyIn(int64_t progress, int64_t currentNum)
{
    AscendC::LocalTensor<T> xLocal = inputQueue.AllocTensor<T>();
    AscendC::DataCopyParams copyParams;
    copyParams.blockCount = 1;
    copyParams.blockLen = currentNum * sizeof(T);
    copyParams.srcStride = 0;
    copyParams.dstStride = 0;
    AscendC::DataCopyPad(xLocal, inputGM[progress * ubLength_], copyParams, {false, 0, 0, 0});
    inputQueue.EnQue(xLocal);
}

template <typename T>
__aicore__ inline void Relu<T>::Compute(int64_t currentNum)
{
    AscendC::LocalTensor<T> xLocal = inputQueue.DeQue<T>();
    AscendC::LocalTensor<T> yLocal = outputQueue.AllocTensor<T>();
    // Relu：逐元素取 max(x, 0)
    AscendC::Max(yLocal, xLocal, zeroLocal, currentNum);
    outputQueue.EnQue<T>(yLocal);
    inputQueue.FreeTensor(xLocal);
}

template <typename T>
__aicore__ inline void Relu<T>::CopyOut(int64_t progress, int64_t currentNum)
{
    AscendC::LocalTensor<T> yLocal = outputQueue.DeQue<T>();
    AscendC::DataCopyParams copyParams;
    copyParams.blockCount = 1;
    copyParams.blockLen = currentNum * sizeof(T);
    copyParams.srcStride = 0;
    copyParams.dstStride = 0;
    AscendC::DataCopyPad(outputGM[progress * ubLength_], yLocal, copyParams);
    outputQueue.FreeTensor(yLocal);
}

template <typename T>
__aicore__ inline void Relu<T>::Process()
{
    int64_t loopCount = (blockLength_ + ubLength_ - 1) / ubLength_;
    for (int64_t i = 0; i < loopCount; i++) {
        // 最后一块按实际剩余长度处理
        int64_t currentNum = (i == (loopCount - 1)) ? (blockLength_ - ubLength_ * i) : ubLength_;
        CopyIn(i, currentNum);
        Compute(currentNum);
        CopyOut(i, currentNum);
    }
}

} // namespace NsRelu
#endif // RELU_H
