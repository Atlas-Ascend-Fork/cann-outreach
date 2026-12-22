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

constexpr int32_t BUFFER_NUM = 1;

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

    // 三条输入队列
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueueX;
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueueX1;
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueueX2;

    // 一条输出队列
    TQue<QuePosition::VECOUT, BUFFER_NUM> outputQueueY;

    // FP16 转 FP32 时使用的临时缓冲区
    TBuf<TPosition::VECCALC> tmpBuf0;
    TBuf<TPosition::VECCALC> tmpBuf1;

    // 三个输入 GM Tensor
    GlobalTensor<T> inputGMX;
    GlobalTensor<T> inputGMX1;
    GlobalTensor<T> inputGMX2;

    // 输出 GM Tensor
    GlobalTensor<T> outputGMY;

    // 当前核的数据长度
    int64_t blockLength_ = 0;

    // 单次 UB 处理的数据长度
    int64_t ubLength_ = 0;

    // 标量属性
    float value_ = 1.0f;
};

// TODO: 实现具体的 kernel 逻辑
template <typename T>
__aicore__ inline void Addcmul<T>::Init(GM_ADDR input, GM_ADDR x1, GM_ADDR x2, GM_ADDR y, const AddcmulTilingData* tilingData)
{
    // TODO: 实现 Init 逻辑
    // 1. 读取 Host 传递的 TilingData
    int64_t totalNum = tilingData->totalNum;
    int64_t blockFactor = tilingData->blockFactor;
    this->ubLength_ = tilingData->ubFactor;
    this->value_ = tilingData->value;

    // 2. 计算当前核在 GM 中的起始偏移
    int64_t blockOffset = static_cast<int64_t>(GetBlockIdx()) * blockFactor;

    // 防止无效切分参数
    if (blockOffset >= totalNum || blockFactor <= 0 || ubLength_ <= 0) {
        return;
    }

    // 3. 计算当前核实际处理的元素数量
    int64_t remainNum = totalNum - blockOffset;
    this->blockLength_ = remainNum < blockFactor ? remainNum : blockFactor;

    // 4. 绑定各个 GlobalTensor
    inputGMX.SetGlobalBuffer((__gm__ T*)input + blockOffset, blockLength_);
    inputGMX1.SetGlobalBuffer((__gm__ T*)x1 + blockOffset, blockLength_);
    inputGMX2.SetGlobalBuffer((__gm__ T*)x2 + blockOffset, blockLength_);
    outputGMY.SetGlobalBuffer((__gm__ T*)y + blockOffset, blockLength_);

    // 5. 为四条队列申请 UB 缓冲区
    pipe.InitBuffer(inputQueueX, BUFFER_NUM, ubLength_ * sizeof(T));
    pipe.InitBuffer(inputQueueX1, BUFFER_NUM, ubLength_ * sizeof(T));
    pipe.InitBuffer(inputQueueX2, BUFFER_NUM, ubLength_ * sizeof(T));
    pipe.InitBuffer(outputQueueY, BUFFER_NUM, ubLength_ * sizeof(T));

    // 6. FP16 分支额外申请 FP32 临时空间
    if constexpr (AscendC::IsSameType<T, half>::value) {
        pipe.InitBuffer(tmpBuf0, ubLength_ * sizeof(float));
        pipe.InitBuffer(tmpBuf1, ubLength_ * sizeof(float));
    }
}

template <typename T>
__aicore__ inline void Addcmul<T>::CopyIn(int64_t progress, int64_t currentNum)
{
    // TODO: 实现 CopyIn 逻辑
    // 1. 从输入队列获取 LocalTensor
    LocalTensor<T> inputLocal = inputQueueX.AllocTensor<T>();
    LocalTensor<T> x1Local = inputQueueX1.AllocTensor<T>();
    LocalTensor<T> x2Local = inputQueueX2.AllocTensor<T>();

    // 2. 当前分片在本核数据中的偏移
    int64_t offset = progress * ubLength_;

    // 3. GM -> UB
    DataCopy(inputLocal, inputGMX[offset], currentNum);
    DataCopy(x1Local, inputGMX1[offset], currentNum);
    DataCopy(x2Local, inputGMX2[offset], currentNum);

    // 4. 将数据放入输入队列
    inputQueueX.EnQue(inputLocal);
    inputQueueX1.EnQue(x1Local);
    inputQueueX2.EnQue(x2Local);
}

template <typename T>
__aicore__ inline void Addcmul<T>::Compute(int64_t currentNum)
{
    // TODO: 实现 Compute 逻辑
     // 1. 从输入队列取出三个 Tensor
    LocalTensor<T> inputLocal = inputQueueX.DeQue<T>();
    LocalTensor<T> x1Local = inputQueueX1.DeQue<T>();
    LocalTensor<T> x2Local = inputQueueX2.DeQue<T>();

    // 2. 为输出申请 LocalTensor
    LocalTensor<T> yLocal = outputQueueY.AllocTensor<T>();
    int32_t count = static_cast<int32_t>(currentNum);

    // 3. FP16 分支：转换成 FP32 计算
    if constexpr (AscendC::IsSameType<T, half>::value) {
        LocalTensor<float> tmp0 = tmpBuf0.Get<float>();
        LocalTensor<float> tmp1 =tmpBuf1.Get<float>();

        // // half -> float
        // Cast(tmp0, x1Local, RoundMode::CAST_NONE, count);
        // Cast(tmp1, x2Local, RoundMode::CAST_NONE, count);
        // PipeBarrier<PIPE_V>();

        // // tmp0 = value * x1
        // Muls(tmp0, tmp0, value_, count);
        // PipeBarrier<PIPE_V>();

        // // tmp0 = value * x1 * x2
        // Mul(tmp0, tmp0, tmp1, count);
        // PipeBarrier<PIPE_V>();

        // // tmp1 不再需要保存 x2，复用它保存 input
        // Cast(tmp1, inputLocal, RoundMode::CAST_NONE, count); 
        // PipeBarrier<PIPE_V>();

        // // tmp0 = input + value * x1 * x2
        // Add(tmp0, tmp1, tmp0, count);
        // PipeBarrier<PIPE_V>();

        // // float -> half
        // Cast(yLocal, tmp0, RoundMode::CAST_RINT, count);
        // PipeBarrier<PIPE_V>();

        // // 舍弃精度
        // Mul(yLocal, x1Local, x2Local, count);
        // Muls(yLocal, yLocal, static_cast<half>(value_), count);
        // Add(yLocal, yLocal, inputLocal, count);

        // 更换API
        Muls(yLocal, x1Local, static_cast<half>(value_), count);
        FusedMulAdd(yLocal, x2Local, inputLocal, count);
    } else {
        // // 4. FP32 分支：直接计算
        // // yLocal = value * x1
        // Muls(yLocal, x1Local, value_, count);
        // PipeBarrier<PIPE_V>();

        // // yLocal = value * x1 * x2
        // Mul(yLocal, yLocal, x2Local, count);
        // PipeBarrier<PIPE_V>();

        // // yLocal = input + value * x1 * x2
        // Add(yLocal, inputLocal, yLocal, count);

        // 更换API
        Muls(yLocal, x1Local, value_, count);
        FusedMulAdd(yLocal, x2Local, inputLocal, count);
    }

    // 5. 计算结果进入输出队列
    outputQueueY.EnQue(yLocal);

    // 6. 释放输入队列中的 LocalTensor
    inputQueueX.FreeTensor(inputLocal);
    inputQueueX1.FreeTensor(x1Local);
    inputQueueX2.FreeTensor(x2Local);
}

template <typename T>
__aicore__ inline void Addcmul<T>::CopyOut(int64_t progress, int64_t currentNum)
{
    // TODO: 实现 CopyOut 逻辑
    // 1. 从输出队列取出计算结果
    LocalTensor<T> yLocal = outputQueueY.DeQue<T>();

    // 2. 计算本次写回偏移
    int64_t offset = progress * ubLength_;

    // 3. UB -> GM
    DataCopy(outputGMY[offset], yLocal, currentNum);

    // 4. 释放输出 LocalTensor
    outputQueueY.FreeTensor(yLocal);
}

template <typename T>
__aicore__ inline void Addcmul<T>::Process()
{
    // TODO: 实现 Process 逻辑
    if (blockLength_ <= 0 || ubLength_ <= 0) {
        return;
    }
    // 向上取整，计算循环次数
    int64_t loopCount =(blockLength_ + ubLength_ - 1) / ubLength_;
    for (int64_t i = 0; i < loopCount; i++) {
        // 当前还剩多少元素没有处理
        int64_t remainNum = blockLength_ - i * ubLength_;

        // 计算本次实际处理的元素数量
        int64_t currentNum = remainNum < ubLength_ ? remainNum : ubLength_;

        CopyIn(i, currentNum);
        Compute(currentNum);
        CopyOut(i, currentNum);
    }
}

} // namespace NsAddcmul
#endif // ADDCMUL_H
