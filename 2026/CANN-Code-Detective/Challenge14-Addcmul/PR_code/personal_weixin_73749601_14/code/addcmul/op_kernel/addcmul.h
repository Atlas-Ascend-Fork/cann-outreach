/*!
 * \file addcmul.h
 * \brief Addcmul 算子 kernel 类定义
 *
 * 计算公式：y = input + value * x1 * x2
 * 系列首个三输入算子：三条 VECIN 队列的 CopyIn 编排、三路 GM 按核切分；
 * kernel 内通过 Mul/Mul/Add + Duplicate 复合计算实现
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
// 单次 UB 计算分块上限：队列与临时 Tensor 最多占用 (4*2+2) * 4096 * 4B = 160KB，
// 为高阶 API 内部临时空间预留足够 UB 余量
constexpr int64_t MAX_UB_CHUNK = 4096;
// MTE 搬运的地址与长度对齐要求（字节）
constexpr int64_t COPY_ALIGN_BYTES = 32;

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
    // 判断本段 GM 访问（起始地址与长度）是否满足 DataCopy 的 32B 对齐要求
    __aicore__ inline bool IsGmAligned(int64_t gmOffset, int64_t currentNum) const;

private:
    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueueInput; // 输入 input
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueueX1;   // 输入 x1
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueueX2;   // 输入 x2
    TQue<QuePosition::VECOUT, BUFFER_NUM> outputQueueY;  // 输出 y
    TBuf<TPosition::VECCALC> mulBuf;   // 临时：value * x1 * x2
    TBuf<TPosition::VECCALC> valueBuf; // 临时：value 向量

    GlobalTensor<T> inputGMInput; // 输入 input 的 GM 起点
    GlobalTensor<T> inputGMX1;    // 输入 x1 的 GM 起点
    GlobalTensor<T> inputGMX2;    // 输入 x2 的 GM 起点
    GlobalTensor<T> outputGMY;   // 输出 y 的 GM 起点

    float value_ = 0.0f;         // 属性：乘积缩放系数（经 tilingData 下发）
    int64_t coreStartOffset_ = 0;  // 本核在全局数据中的起始偏移
    int64_t blockLength_ = 0;      // 本核需要处理的元素数量
    int64_t ubLength_ = 0;         // 实际每次 UB 循环处理的元素数量，不超过 MAX_UB_CHUNK
};

// 判断本段 GM 访问（起始地址与长度）是否满足 DataCopy 的 32B 对齐要求
template <typename T>
__aicore__ inline bool Addcmul<T>::IsGmAligned(int64_t gmOffset, int64_t currentNum) const
{
    return gmOffset * static_cast<int64_t>(sizeof(T)) % COPY_ALIGN_BYTES == 0 &&
           currentNum * static_cast<int64_t>(sizeof(T)) % COPY_ALIGN_BYTES == 0;
}

// Addcmul 算子核函数实现：CopyIn -> Compute -> CopyOut 三段式流水
template <typename T>
__aicore__ inline void Addcmul<T>::Init(GM_ADDR input, GM_ADDR x1, GM_ADDR x2, GM_ADDR y,
                                        const AddcmulTilingData* tilingData)
{
    // 属性 value 经 tilingData 下发到 kernel 侧
    value_ = tilingData->value;
    inputGMInput.SetGlobalBuffer((__gm__ T*)input);
    inputGMX1.SetGlobalBuffer((__gm__ T*)x1);
    inputGMX2.SetGlobalBuffer((__gm__ T*)x2);
    outputGMY.SetGlobalBuffer((__gm__ T*)y);

    // 多核数据切分：三个输入与一个输出均按 GetBlockIdx() 计算本核起始偏移
    coreStartOffset_ = static_cast<int64_t>(AscendC::GetBlockIdx()) * tilingData->blockFactor;
    if (coreStartOffset_ >= tilingData->totalNum) {
        // 尾核无数据需要处理
        blockLength_ = 0;
        return;
    }
    int64_t remainNum = tilingData->totalNum - coreStartOffset_;
    blockLength_ = remainNum < tilingData->blockFactor ? remainNum : tilingData->blockFactor;

    if (tilingData->ubFactor > 0) {
        // 分块向上取整到 32B 对齐的元素数，保证队列内每个缓冲区起始地址 32B 对齐
        int64_t alignElems = COPY_ALIGN_BYTES / static_cast<int64_t>(sizeof(T));
        int64_t rawChunk = tilingData->ubFactor < MAX_UB_CHUNK ? tilingData->ubFactor : MAX_UB_CHUNK;
        ubLength_ = (rawChunk + alignElems - 1) / alignElems * alignElems;
        // 为三条输入队列与输出队列分配 UB 内存（双缓冲）
        pipe.InitBuffer(inputQueueInput, BUFFER_NUM, ubLength_ * sizeof(T));
        pipe.InitBuffer(inputQueueX1, BUFFER_NUM, ubLength_ * sizeof(T));
        pipe.InitBuffer(inputQueueX2, BUFFER_NUM, ubLength_ * sizeof(T));
        pipe.InitBuffer(outputQueueY, BUFFER_NUM, ubLength_ * sizeof(T));
        // 为复合计算分配临时 Tensor
        pipe.InitBuffer(mulBuf, ubLength_ * sizeof(T));
        pipe.InitBuffer(valueBuf, ubLength_ * sizeof(T));
    }
}

template <typename T>
__aicore__ inline void Addcmul<T>::CopyIn(int64_t progress, int64_t currentNum)
{
    // 三条 VECIN 队列的搬运编排：各队列独立 AllocTensor -> DataCopy -> EnQue
    LocalTensor<T> inputLocal = inputQueueInput.AllocTensor<T>();
    LocalTensor<T> x1Local = inputQueueX1.AllocTensor<T>();
    LocalTensor<T> x2Local = inputQueueX2.AllocTensor<T>();
    int64_t gmOffset = coreStartOffset_ + progress * ubLength_;
    if (IsGmAligned(gmOffset, currentNum)) {
        // 对齐时走 DataCopy 快路径
        DataCopy(inputLocal, inputGMInput[gmOffset], static_cast<uint32_t>(currentNum));
        DataCopy(x1Local, inputGMX1[gmOffset], static_cast<uint32_t>(currentNum));
        DataCopy(x2Local, inputGMX2[gmOffset], static_cast<uint32_t>(currentNum));
    } else {
        // 未对齐时回退 DataCopyPad，保证任意形状/偏移下的正确性
        DataCopyExtParams copyParams;
        copyParams.blockCount = 1;
        copyParams.blockLen = static_cast<uint32_t>(currentNum * sizeof(T));
        copyParams.srcStride = 0;
        copyParams.dstStride = 0;
        DataCopyPadExtParams<T> padParams{true, 0, 0, 0};
        DataCopyPad(inputLocal, inputGMInput[gmOffset], copyParams, padParams);
        DataCopyPad(x1Local, inputGMX1[gmOffset], copyParams, padParams);
        DataCopyPad(x2Local, inputGMX2[gmOffset], copyParams, padParams);
    }
    inputQueueInput.EnQue(inputLocal);
    inputQueueX1.EnQue(x1Local);
    inputQueueX2.EnQue(x2Local);
}

template <typename T>
__aicore__ inline void Addcmul<T>::Compute(int64_t currentNum)
{
    LocalTensor<T> inputLocal = inputQueueInput.DeQue<T>();
    LocalTensor<T> x1Local = inputQueueX1.DeQue<T>();
    LocalTensor<T> x2Local = inputQueueX2.DeQue<T>();
    LocalTensor<T> yLocal = outputQueueY.AllocTensor<T>();
    LocalTensor<T> mulLocal = mulBuf.Get<T>();
    LocalTensor<T> valueLocal = valueBuf.Get<T>();
    // 高阶 API 复合计算：y = input + value * x1 * x2
    AscendC::Mul(mulLocal, x1Local, x2Local, static_cast<uint32_t>(currentNum));        // mul = x1 * x2
    AscendC::Duplicate(valueLocal, static_cast<T>(value_), static_cast<uint32_t>(currentNum)); // value 向量广播
    AscendC::Mul(mulLocal, mulLocal, valueLocal, static_cast<uint32_t>(currentNum));     // mul = value * x1 * x2
    AscendC::Add(yLocal, inputLocal, mulLocal, static_cast<uint32_t>(currentNum));       // y = input + value * x1 * x2
    outputQueueY.EnQue<T>(yLocal);
    inputQueueInput.FreeTensor(inputLocal);
    inputQueueX1.FreeTensor(x1Local);
    inputQueueX2.FreeTensor(x2Local);
}

template <typename T>
__aicore__ inline void Addcmul<T>::CopyOut(int64_t progress, int64_t currentNum)
{
    LocalTensor<T> yLocal = outputQueueY.DeQue<T>();
    int64_t gmOffset = coreStartOffset_ + progress * ubLength_;
    if (IsGmAligned(gmOffset, currentNum)) {
        DataCopy(outputGMY[gmOffset], yLocal, static_cast<uint32_t>(currentNum));
    } else {
        DataCopyExtParams copyParams;
        copyParams.blockCount = 1;
        copyParams.blockLen = static_cast<uint32_t>(currentNum * sizeof(T));
        copyParams.srcStride = 0;
        copyParams.dstStride = 0;
        DataCopyPad(outputGMY[gmOffset], yLocal, copyParams);
    }
    outputQueueY.FreeTensor(yLocal);
}

template <typename T>
__aicore__ inline void Addcmul<T>::Process()
{
    if (blockLength_ <= 0 || ubLength_ <= 0) {
        return;
    }
    // 按 ubLength_ 分块处理本核数据，尾块长度可能小于 ubLength_；双缓冲流水：相邻循环的 CopyIn 与 CopyOut 交替并行
    int64_t loopCount = (blockLength_ + ubLength_ - 1) / ubLength_;
    for (int64_t i = 0; i < loopCount; i++) {
        int64_t remainNum = blockLength_ - i * ubLength_;
        int64_t currentNum = remainNum < ubLength_ ? remainNum : ubLength_;
        CopyIn(i, currentNum);
        Compute(currentNum);
        CopyOut(i, currentNum);
    }
}

} // namespace NsAddcmul
#endif // ADDCMUL_H
