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

// DataCopy 要求搬运长度为 32 字节整数倍；尾块长度非对齐时改用 DataCopyPad。
// CANN 9.0 (ascend910b) 已核实用法：DataCopyExtParams{blockCount, blockLen(字节),
// srcStride(GM侧字节/UB侧dataBlock), dstStride}；GM→UB 4 参含 padParams，
// UB→GM 3 参无 padParams（写 GM 时硬件自动丢弃 padding）。
constexpr int64_t DATA_BLOCK_BYTES = 32;

// 判断元素数是否为 32B 对齐（float:8 元素, half:16 元素）
template <typename T>
__aicore__ inline bool IsCopyAligned(int64_t num)
{
    return (num * static_cast<int64_t>(sizeof(T)) % DATA_BLOCK_BYTES) == 0;
}

// 构造 GM->UB / UB->GM 的 DataCopyPad 扩展参数：
// blockLen 直接传有效字节数（可非 32B 对齐，禁止向上对齐，多搬会越界），
// stride 为块间 gap，连续拷贝均为 0（GM 侧字节、UB 侧 dataBlock 单位，此处同为 0）。
template <typename T>
__aicore__ inline DataCopyExtParams MakeCopyExtParams(int64_t currentNum)
{
    DataCopyExtParams cp{};
    cp.blockCount = 1;
    cp.blockLen = static_cast<uint32_t>(currentNum * static_cast<int64_t>(sizeof(T)));
    cp.srcStride = 0;
    cp.dstStride = 0;
    return cp;
}

// padParams 仅 GM->UB 方向有效；leftPadding/rightPadding 均不超过 32B，
// 置 0 时尾块 dummy 由硬件用源块首元素值填充，写 GM 时自动丢弃。
template <typename T>
__aicore__ inline DataCopyPadExtParams<T> MakeCopyPadExtParams()
{
    DataCopyPadExtParams<T> pad{};
    pad.leftPadding = 0;
    pad.rightPadding = 0;
    return pad;
}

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
    GlobalTensor<T> x1GM;
    GlobalTensor<T> x2GM;
    GlobalTensor<T> outputGMY;

    int64_t blockLength_ = 0;
    int64_t ubLength_ = 0;
    int64_t totalNum_ = 0;
    float value_ = 0.0f;
};

template <typename T>
__aicore__ inline void Addcmul<T>::Init(GM_ADDR input, GM_ADDR x1, GM_ADDR x2, GM_ADDR y, const AddcmulTilingData* tilingData)
{
    blockLength_ = tilingData->blockFactor;
    ubLength_ = tilingData->ubFactor;
    totalNum_ = tilingData->totalNum;
    value_ = tilingData->value;

    int64_t blockIdx = GetBlockIdx();
    inputGMX.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(input) + blockIdx * blockLength_);
    x1GM.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x1) + blockIdx * blockLength_);
    x2GM.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x2) + blockIdx * blockLength_);
    outputGMY.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(y) + blockIdx * blockLength_);

    pipe.InitBuffer(inputQueueX, BUFFER_NUM, ubLength_ * sizeof(T));
    pipe.InitBuffer(inputQueueX1, BUFFER_NUM, ubLength_ * sizeof(T));
    pipe.InitBuffer(inputQueueX2, BUFFER_NUM, ubLength_ * sizeof(T));
    pipe.InitBuffer(outputQueueY, BUFFER_NUM, ubLength_ * sizeof(T));
}

template <typename T>
__aicore__ inline void Addcmul<T>::CopyIn(int64_t progress, int64_t currentNum)
{
    LocalTensor<T> inputLocal = inputQueueX.AllocTensor<T>();
    LocalTensor<T> x1Local = inputQueueX1.AllocTensor<T>();
    LocalTensor<T> x2Local = inputQueueX2.AllocTensor<T>();

    if (IsCopyAligned<T>(currentNum)) {
        DataCopy(inputLocal, inputGMX[progress], currentNum);
        DataCopy(x1Local, x1GM[progress], currentNum);
        DataCopy(x2Local, x2GM[progress], currentNum);
    } else {
        // 尾块长度非 32B 对齐，改用 DataCopyPad：blockLen 传有效字节数（可非对齐），
        // GM 只读有效字节（零越界读），UB 侧补齐的 dummy 由硬件用首元素值填充。
        DataCopyExtParams cp = MakeCopyExtParams<T>(currentNum);
        DataCopyPadExtParams<T> pad = MakeCopyPadExtParams<T>();
        DataCopyPad(inputLocal, inputGMX[progress], cp, pad);
        DataCopyPad(x1Local, x1GM[progress], cp, pad);
        DataCopyPad(x2Local, x2GM[progress], cp, pad);
    }

    inputQueueX.EnQue(inputLocal);
    inputQueueX1.EnQue(x1Local);
    inputQueueX2.EnQue(x2Local);
}

template <typename T>
__aicore__ inline void Addcmul<T>::Compute(int64_t currentNum)
{
    LocalTensor<T> inputLocal = inputQueueX.DeQue<T>();
    LocalTensor<T> x1Local = inputQueueX1.DeQue<T>();
    LocalTensor<T> x2Local = inputQueueX2.DeQue<T>();
    LocalTensor<T> outputLocal = outputQueueY.AllocTensor<T>();

    Mul(outputLocal, x1Local, x2Local, currentNum);
    Muls(outputLocal, outputLocal, static_cast<T>(value_), currentNum);
    Add(outputLocal, inputLocal, outputLocal, currentNum);

    inputQueueX.FreeTensor(inputLocal);
    inputQueueX1.FreeTensor(x1Local);
    inputQueueX2.FreeTensor(x2Local);
    outputQueueY.EnQue(outputLocal);
}

template <typename T>
__aicore__ inline void Addcmul<T>::CopyOut(int64_t progress, int64_t currentNum)
{
    LocalTensor<T> outputLocal = outputQueueY.DeQue<T>();
    if (IsCopyAligned<T>(currentNum)) {
        DataCopy(outputGMY[progress], outputLocal, currentNum);
    } else {
        // 尾块非对齐，UB->GM 方向 3 参无 padParams：blockLen 传有效字节数，
        // 写 GM 时硬件自动丢弃 padding，只写回有效元素，避免 GM 越界写
        DataCopyExtParams cp = MakeCopyExtParams<T>(currentNum);
        DataCopyPad(outputGMY[progress], outputLocal, cp);
    }
    outputQueueY.FreeTensor(outputLocal);
}

template <typename T>
__aicore__ inline void Addcmul<T>::Process()
{
    int64_t blockIdx = GetBlockIdx();
    int64_t totalNum = totalNum_;
    int64_t blockStart = blockIdx * blockLength_;
    int64_t blockEnd = blockStart + blockLength_;
    if (blockEnd > totalNum) {
        blockEnd = totalNum;
    }
    int64_t blockNum = blockEnd - blockStart;

    int64_t progress = 0;
    while (progress < blockNum) {
        int64_t currentNum = ubLength_;
        if (progress + currentNum > blockNum) {
            currentNum = blockNum - progress;
        }
        // 对齐到 32B：CopyIn 搬 currentNum 个有效元素（DataCopyPad 内部自动补齐 UB 到 32B）；
        // Compute 按 alignedNum 执行（向量 API 需 32B 对齐，UB 内尾块垃圾元素被丢弃不影响正确性）；
        // CopyOut 写回 currentNum 个有效元素，GM 零越界写。
        int64_t alignedNum = currentNum;
        if (!IsCopyAligned<T>(alignedNum)) {
            int64_t blockElems = DATA_BLOCK_BYTES / static_cast<int64_t>(sizeof(T));
            alignedNum = (currentNum + blockElems - 1) / blockElems * blockElems;
        }
        CopyIn(progress, currentNum);
        Compute(alignedNum);
        CopyOut(progress, currentNum);
        progress += currentNum;
    }
}

} // namespace NsAddcmul
#endif // ADDCMUL_H
