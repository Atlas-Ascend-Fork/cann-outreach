/*!
 * \file less_equal.h
 * \brief LessEqual 算子 kernel 类定义
 *
 * 计算公式：y = (x1 <= x2)，输出为 bool（uint8，1 字节/元素）
 * 系列首个输出类型与输入不同的算子：输出队列按 1 字节分配；
 * kernel 侧通过 Compare + Select 数据通路完成比较与选择，
 * 管理掩码与真/假值三块临时 Tensor
 */

#ifndef LESS_EQUAL_H
#define LESS_EQUAL_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "less_equal_tiling_data.h"
#include "less_equal_tiling_key.h"

namespace NsLessEqual {

using namespace AscendC;

constexpr int32_t BUFFER_NUM = 2;
// 单次 UB 计算分块上限：队列与临时 Tensor 最多占用 (2*2*4+2*1+3*2) * 4096 ≈ 110KB，
// 为低阶指令内部同步预留足够 UB 余量
constexpr int64_t MAX_UB_CHUNK = 4096;
// MTE 搬运的地址与长度对齐要求（字节）
constexpr int64_t COPY_ALIGN_BYTES = 32;
// Compare/Select/Cast 的 256B 对齐要求（按最小 1 字节元素即 256 元素）
constexpr int64_t CMP_ALIGN_ELEMS = 256;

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
    // 判断本段 GM 访问（起始地址与长度）是否满足 DataCopy 的 32B 对齐要求
    __aicore__ inline bool IsGmAligned(int64_t gmOffset, int64_t currentNum, int64_t elemSize) const;

private:
    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueueX1;  // 输入 x1
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueueX2;  // 输入 x2
    TQue<QuePosition::VECOUT, BUFFER_NUM> outputQueueY; // 输出 y（bool/uint8 1 字节）
    TBuf<TPosition::VECCALC> maskBuf;   // 临时：bit-packed 比较掩码
    TBuf<TPosition::VECCALC> trueBuf;   // 临时：真值向量（half 域）
    TBuf<TPosition::VECCALC> resultBuf; // 临时：Select 结果（half 域）

    GlobalTensor<T> inputGMX1;        // 输入 x1 的 GM 起点
    GlobalTensor<T> inputGMX2;        // 输入 x2 的 GM 起点
    GlobalTensor<uint8_t> outputGMY; // 输出 y 的 GM 起点

    int64_t coreStartOffset_ = 0;  // 本核在全局数据中的起始偏移
    int64_t blockLength_ = 0;      // 本核需要处理的元素数量
    int64_t ubLength_ = 0;         // 实际每次 UB 循环处理的元素数量，不超过 MAX_UB_CHUNK
};

// 判断本段 GM 访问（起始地址与长度）是否满足 DataCopy 的 32B 对齐要求
template <typename T>
__aicore__ inline bool LessEqual<T>::IsGmAligned(int64_t gmOffset, int64_t currentNum, int64_t elemSize) const
{
    return gmOffset * elemSize % COPY_ALIGN_BYTES == 0 &&
           currentNum * elemSize % COPY_ALIGN_BYTES == 0;
}

// LessEqual 算子核函数实现：CopyIn -> Compute -> CopyOut 三段式流水
template <typename T>
__aicore__ inline void LessEqual<T>::Init(GM_ADDR x1, GM_ADDR x2, GM_ADDR y,
                                          const LessEqualTilingData* tilingData)
{
    inputGMX1.SetGlobalBuffer((__gm__ T*)x1);
    inputGMX2.SetGlobalBuffer((__gm__ T*)x2);
    // 异构输出：y 为 bool（uint8 1 字节/元素），与输入 dtype 解耦
    outputGMY.SetGlobalBuffer((__gm__ uint8_t*)y);

    // 多核数据切分：两个输入与一个输出均按 GetBlockIdx() 计算本核起始偏移
    coreStartOffset_ = static_cast<int64_t>(AscendC::GetBlockIdx()) * tilingData->blockFactor;
    if (coreStartOffset_ >= tilingData->totalNum) {
        // 尾核无数据需要处理
        blockLength_ = 0;
        return;
    }
    int64_t remainNum = tilingData->totalNum - coreStartOffset_;
    blockLength_ = remainNum < tilingData->blockFactor ? remainNum : tilingData->blockFactor;

    if (tilingData->ubFactor > 0) {
        // 分块向上取整到 256 元素（Compare/Select/Cast 的对齐粒度），不超过 MAX_UB_CHUNK
        int64_t rawChunk = tilingData->ubFactor < MAX_UB_CHUNK ? tilingData->ubFactor : MAX_UB_CHUNK;
        ubLength_ = (rawChunk + CMP_ALIGN_ELEMS - 1) / CMP_ALIGN_ELEMS * CMP_ALIGN_ELEMS;
        // 输入 x1/x2 两条 VECIN 双缓冲队列；输出 y 按 1 字节分配（异构输出关键点）
        pipe.InitBuffer(inputQueueX1, BUFFER_NUM, ubLength_ * sizeof(T));
        pipe.InitBuffer(inputQueueX2, BUFFER_NUM, ubLength_ * sizeof(T));
        pipe.InitBuffer(outputQueueY, BUFFER_NUM, ubLength_ * sizeof(uint8_t));
        // 掩码与真/假值三块临时 Tensor（Compare + Select 数据通路）
        pipe.InitBuffer(maskBuf, ubLength_ * sizeof(uint8_t));  // bit-packed 比较掩码
        pipe.InitBuffer(trueBuf, ubLength_ * sizeof(half));    // 真值向量（half 域）
        pipe.InitBuffer(resultBuf, ubLength_ * sizeof(half));  // Select 结果（half 域）
    }
}

template <typename T>
__aicore__ inline void LessEqual<T>::CopyIn(int64_t progress, int64_t currentNum)
{
    LocalTensor<T> x1Local = inputQueueX1.AllocTensor<T>();
    LocalTensor<T> x2Local = inputQueueX2.AllocTensor<T>();
    // 双输入队列的搬运编排：各队列独立 AllocTensor -> DataCopy -> EnQue
    int64_t gmOffset = coreStartOffset_ + progress * ubLength_;
    if (IsGmAligned(gmOffset, currentNum, static_cast<int64_t>(sizeof(T)))) {
        // 对齐时走 DataCopy 快路径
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
        DataCopyPad(x1Local, inputGMX1[gmOffset], copyParams, padParams);
        DataCopyPad(x2Local, inputGMX2[gmOffset], copyParams, padParams);
    }
    inputQueueX1.EnQue(x1Local);
    inputQueueX2.EnQue(x2Local);
}

template <typename T>
__aicore__ inline void LessEqual<T>::Compute(int64_t currentNum)
{
    LocalTensor<T> x1Local = inputQueueX1.DeQue<T>();
    LocalTensor<T> x2Local = inputQueueX2.DeQue<T>();
    LocalTensor<uint8_t> yLocal = outputQueueY.AllocTensor<uint8_t>();
    LocalTensor<uint8_t> maskLocal = maskBuf.Get<uint8_t>();
    LocalTensor<half> trueLocal = trueBuf.Get<half>();
    LocalTensor<half> resultLocal = resultBuf.Get<half>();

    // Compare/Select/Cast 的 count 需满足 256 元素对齐，向上取整（多算部分不写出）
    int64_t alignedNum = (currentNum + CMP_ALIGN_ELEMS - 1) / CMP_ALIGN_ELEMS * CMP_ALIGN_ELEMS;

    // 1) 比较掩码生成：mask = (x1 <= x2)，bit-packed（每 8 个结果打包成 1 字节）
    AscendC::Compare(maskLocal, x1Local, x2Local, AscendC::CMPMODE::LE,
                     static_cast<uint32_t>(alignedNum));
    AscendC::PipeBarrier<PIPE_V>();

    // 2) 真假值选择：掩码为真取 1，否则取 0（half 域，保证输出干净的 bool 0/1）
    AscendC::Duplicate(trueLocal, static_cast<half>(1.0f), static_cast<uint32_t>(alignedNum));
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Select(resultLocal, maskLocal, trueLocal, static_cast<half>(0.0f),
                    AscendC::SELMODE::VSEL_TENSOR_SCALAR_MODE, static_cast<uint32_t>(alignedNum));
    AscendC::PipeBarrier<PIPE_V>();

    // 3) half 转回 uint8 输出（bool 语义 0/1）
    AscendC::Cast(yLocal, resultLocal, AscendC::RoundMode::CAST_RINT,
                  static_cast<uint32_t>(alignedNum));

    outputQueueY.EnQue<uint8_t>(yLocal);
    inputQueueX1.FreeTensor(x1Local);
    inputQueueX2.FreeTensor(x2Local);
}

template <typename T>
__aicore__ inline void LessEqual<T>::CopyOut(int64_t progress, int64_t currentNum)
{
    LocalTensor<uint8_t> yLocal = outputQueueY.DeQue<uint8_t>();
    // 异构输出：bool 输出按 1 字节元素做对齐判断与搬运
    int64_t gmOffset = coreStartOffset_ + progress * ubLength_;
    if (IsGmAligned(gmOffset, currentNum, static_cast<int64_t>(sizeof(uint8_t)))) {
        DataCopy(outputGMY[gmOffset], yLocal, static_cast<uint32_t>(currentNum));
    } else {
        DataCopyExtParams copyParams;
        copyParams.blockCount = 1;
        copyParams.blockLen = static_cast<uint32_t>(currentNum * sizeof(uint8_t));
        copyParams.srcStride = 0;
        copyParams.dstStride = 0;
        DataCopyPad(outputGMY[gmOffset], yLocal, copyParams);
    }
    outputQueueY.FreeTensor(yLocal);
}

template <typename T>
__aicore__ inline void LessEqual<T>::Process()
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

} // namespace NsLessEqual
#endif // LESS_EQUAL_H
