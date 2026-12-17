/*!
 * \file addcmul.h
 * \brief Addcmul 算子 kernel 类定义
 *
 * 计算公式：y = input + value * x1 * x2
 * 三输入算子：三条 VECIN 队列 + 一条 VECOUT 队列，双缓冲流水
 */

#ifndef ADDCMUL_H
#define ADDCMUL_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "addcmul_tiling_data.h"
#include "addcmul_tiling_key.h"

namespace NsAddcmul {

using namespace AscendC;

constexpr int32_t BUFFER_NUM = 2;       // 每队列 buffer 块数（双缓冲）
constexpr int64_t UB_BLOCK_BYTES = 32;  // UB / GM 搬运的 32B 对齐粒度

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
    // 三条输入队列 + 一条输出队列，深度均为 BUFFER_NUM，形成 CopyIn/Compute/CopyOut 流水
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueueX;
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueueX1;
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueueX2;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outputQueueY;

    GlobalTensor<T> inputGMX;
    GlobalTensor<T> inputGMX1;
    GlobalTensor<T> inputGMX2;
    GlobalTensor<T> outputGMY;

    int64_t blockLength_ = 0;  // 每核处理的元素数（多核切分步长）
    int64_t coreLength_ = 0;   // 当前核实际处理的元素数（最后一核取余量）
    int64_t ubLength_ = 0;     // 单轮 UB 处理的元素数
    int64_t alignElems_ = 8;   // 32B 对应的元素个数：fp32 -> 8，fp16 -> 16
    float value_ = 1.0f;       // 属性 value，经 tilingData 下发
};

template <typename T>
__aicore__ inline void Addcmul<T>::Init(GM_ADDR input, GM_ADDR x1, GM_ADDR x2, GM_ADDR y,
                                        const AddcmulTilingData* tilingData)
{
    // 1. 属性 value 经 tilingData 下发到 kernel 侧
    this->value_ = tilingData->value;

    // 2. 每核处理长度由 tiling 下发；最后一核处理余量，保证各核元素数之和等于 totalNum
    int64_t totalNum = tilingData->totalNum;
    int64_t blockIdx = static_cast<int64_t>(AscendC::GetBlockIdx());
    int64_t blockNum = static_cast<int64_t>(AscendC::GetBlockNum());
    int64_t blockLength = tilingData->blockFactor;
    if (blockLength <= 0) {
        blockLength = (blockNum > 0) ? (totalNum / blockNum) : totalNum;
    }
    this->blockLength_ = blockLength;
    int64_t coreLength = blockLength;
    if (blockIdx == blockNum - 1) {
        coreLength = totalNum - blockLength * blockIdx;
    }
    if (coreLength > blockLength) {
        coreLength = blockLength;
    }
    if (coreLength <= 0) {
        this->coreLength_ = 0;
        this->ubLength_ = 0;
        return;
    }
    this->coreLength_ = coreLength;

    // 3. 单轮 UB 处理元素数
    int64_t ubLength = tilingData->ubFactor;
    if (ubLength <= 0 || ubLength > coreLength) {
        ubLength = coreLength;
    }
    this->ubLength_ = ubLength;

    // 4. 32B 对齐所需的元素个数：fp32 -> 8，fp16 -> 16
    this->alignElems_ = UB_BLOCK_BYTES / static_cast<int64_t>(sizeof(T));
    if (this->alignElems_ < 1) {
        this->alignElems_ = 1;
    }

    // 5. 三路输入与一路输出共用同一个偏移切分（关键的多路 GM 切分逻辑），
    //    偏移量为 blockLength 的整数倍，天然满足 32B 对齐
    int64_t gmOffset = blockLength * blockIdx;
    inputGMX.SetGlobalBuffer((__gm__ T*)input + gmOffset, coreLength);
    inputGMX1.SetGlobalBuffer((__gm__ T*)x1 + gmOffset, coreLength);
    inputGMX2.SetGlobalBuffer((__gm__ T*)x2 + gmOffset, coreLength);
    outputGMY.SetGlobalBuffer((__gm__ T*)y + gmOffset, coreLength);

    // 6. 为三条输入队列、一条输出队列分配 UB 内存
    pipe.InitBuffer(inputQueueX, BUFFER_NUM, ubLength * sizeof(T));
    pipe.InitBuffer(inputQueueX1, BUFFER_NUM, ubLength * sizeof(T));
    pipe.InitBuffer(inputQueueX2, BUFFER_NUM, ubLength * sizeof(T));
    pipe.InitBuffer(outputQueueY, BUFFER_NUM, ubLength * sizeof(T));
}

template <typename T>
__aicore__ inline void Addcmul<T>::Process()
{
    if (this->coreLength_ <= 0 || this->ubLength_ <= 0) {
        return;
    }
    // 循环次数按本核实际长度上取整，最后一块取余量
    int64_t loopCount = (this->coreLength_ + this->ubLength_ - 1) / this->ubLength_;
    for (int64_t i = 0; i < loopCount; i++) {
        int64_t currentNum = this->ubLength_;
        if (i == loopCount - 1) {
            currentNum = this->coreLength_ - i * this->ubLength_;
        }
        CopyIn(i, currentNum);
        Compute(currentNum);
        CopyOut(i, currentNum);
    }
}

template <typename T>
__aicore__ inline void Addcmul<T>::CopyIn(int64_t progress, int64_t currentNum)
{
    LocalTensor<T> xLocal = inputQueueX.AllocTensor<T>();
    LocalTensor<T> x1Local = inputQueueX1.AllocTensor<T>();
    LocalTensor<T> x2Local = inputQueueX2.AllocTensor<T>();
    int64_t offset = progress * this->ubLength_;
    if (currentNum % this->alignElems_ == 0) {
        // 32B 对齐，普通搬运
        DataCopy(xLocal, inputGMX[offset], currentNum);
        DataCopy(x1Local, inputGMX1[offset], currentNum);
        DataCopy(x2Local, inputGMX2[offset], currentNum);
    } else {
        // 尾块非对齐，用 DataCopyPad 按实际长度搬运，避免被静默截断
        DataCopyExtParams copyParams{1, static_cast<uint32_t>(currentNum * sizeof(T)), 0, 0, 0};
        DataCopyPadExtParams<T> padParams;
        DataCopyPad(xLocal, inputGMX[offset], copyParams, padParams);
        DataCopyPad(x1Local, inputGMX1[offset], copyParams, padParams);
        DataCopyPad(x2Local, inputGMX2[offset], copyParams, padParams);
    }
    inputQueueX.EnQue(xLocal);
    inputQueueX1.EnQue(x1Local);
    inputQueueX2.EnQue(x2Local);
}

template <typename T>
__aicore__ inline void Addcmul<T>::Compute(int64_t currentNum)
{
    LocalTensor<T> xLocal = inputQueueX.DeQue<T>();
    LocalTensor<T> x1Local = inputQueueX1.DeQue<T>();
    LocalTensor<T> x2Local = inputQueueX2.DeQue<T>();
    LocalTensor<T> yLocal = outputQueueY.AllocTensor<T>();

    // y = input + value * x1 * x2
    Mul(yLocal, x1Local, x2Local, currentNum);                        // x1 * x2
    Muls(yLocal, yLocal, static_cast<T>(this->value_), currentNum);   // value * x1 * x2
    Add(yLocal, xLocal, yLocal, currentNum);                          // input + value * x1 * x2

    outputQueueY.EnQue<T>(yLocal);
    inputQueueX.FreeTensor(xLocal);
    inputQueueX1.FreeTensor(x1Local);
    inputQueueX2.FreeTensor(x2Local);
}

template <typename T>
__aicore__ inline void Addcmul<T>::CopyOut(int64_t progress, int64_t currentNum)
{
    LocalTensor<T> yLocal = outputQueueY.DeQue<T>();
    int64_t offset = progress * this->ubLength_;
    if (currentNum % this->alignElems_ == 0) {
        DataCopy(outputGMY[offset], yLocal, currentNum);
    } else {
        DataCopyExtParams copyParams{1, static_cast<uint32_t>(currentNum * sizeof(T)), 0, 0, 0};
        DataCopyPad(outputGMY[offset], yLocal, copyParams);
    }
    outputQueueY.FreeTensor(yLocal);
}

} // namespace NsAddcmul
#endif // ADDCMUL_H
