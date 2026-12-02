/*!
 * \file less_equal.h
 * \brief LessEqual 算子 kernel 类定义
 */

#ifndef LESSEQUAL_H
#define LESSEQUAL_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "less_equal_tiling_data.h"
#include "less_equal_tiling_key.h"

#include <type_traits>

namespace NsLessEqual {

using namespace AscendC;

constexpr int32_t BUFFER_NUM = 2;
constexpr int64_t COMPUTE_ALIGN_BYTES = 256; // Compare/Select 按 256 字节对齐取整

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
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueueX1;  // x1
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueueX2;  // x2
    TQue<QuePosition::VECOUT, BUFFER_NUM> outputQueueY; // y（bool，1 字节/元素）
    TBuf<QuePosition::VECCALC> tmpBuffer_;              // Cast 中转缓冲（T -> half -> int8）

    GlobalTensor<T> inputGMX1;
    GlobalTensor<T> inputGMX2;
    // 与官方 less 算子一致：Compare/Select 的掩码与结果载体使用 int8_t
    // （输出为 bool/uint8，0/1 的比特表示与 int8 相同，搬出时按字节拷贝）
    GlobalTensor<int8_t> outputGMY;

    int64_t blockLength_ = 0;
    int64_t ubLength_ = 0;
};

template <typename T>
__aicore__ inline void LessEqual<T>::Init(GM_ADDR x1, GM_ADDR x2, GM_ADDR y, const LessEqualTilingData* tilingData)
{
    int64_t blockIdx = AscendC::GetBlockIdx();
    int64_t blockFactor = tilingData->blockFactor;

    // 本核实际处理的元素数：尾核可能不足 blockFactor
    blockLength_ = tilingData->totalNum - blockFactor * blockIdx;
    blockLength_ = (blockLength_ > blockFactor) ? blockFactor : blockLength_;
    blockLength_ = (blockLength_ > 0) ? blockLength_ : 0;

    // 单次 UB 循环处理的元素数
    int64_t ubFactor = tilingData->ubFactor;
    ubLength_ = ((ubFactor > 0) && (ubFactor < blockLength_)) ? ubFactor : blockLength_;

    if (blockLength_ == 0) {
        return; // 本核无数据
    }

    // 多核切分：两路输入与输出均从 blockFactor * blockIdx 处开始（blockFactor 已按 32 字节对齐）
    int64_t offset = blockFactor * blockIdx;
    inputGMX1.SetGlobalBuffer((__gm__ T*)x1 + offset, blockLength_);
    inputGMX2.SetGlobalBuffer((__gm__ T*)x2 + offset, blockLength_);
    // 输出为 bool（uint8，1 字节/元素），与输入 dtype 解耦
    outputGMY.SetGlobalBuffer((__gm__ int8_t*)y + offset, blockLength_);

    // buffer 按 32 字节向上取整，作为 DataCopy 的搬运粒度
    constexpr int64_t blockElems = 32 / sizeof(T);
    int64_t copyAllocLen = ((ubLength_ + blockElems - 1) / blockElems) * blockElems;
    // Compare/Select 要求元素数按 256 字节对齐，buffer 必须按该对齐量分配，否则会越界读写
    constexpr int64_t computeAlignElems = COMPUTE_ALIGN_BYTES / sizeof(T);
    int64_t computeLen = ((ubLength_ + computeAlignElems - 1) / computeAlignElems) * computeAlignElems;
    int64_t inAllocLen = (computeLen > copyAllocLen) ? computeLen : copyAllocLen;
    // 输出为 bool（uint8，1 字节/元素），掩码与结果同尺寸
    int64_t outAllocLen = inAllocLen;

    pipe.InitBuffer(inputQueueX1, BUFFER_NUM, static_cast<uint32_t>(inAllocLen * sizeof(T)));
    pipe.InitBuffer(inputQueueX2, BUFFER_NUM, static_cast<uint32_t>(inAllocLen * sizeof(T)));
    pipe.InitBuffer(outputQueueY, BUFFER_NUM, static_cast<uint32_t>(outAllocLen * sizeof(int8_t)));
    // Cast 中转缓冲：float -> half 需要 half 尺寸空间
    pipe.InitBuffer(tmpBuffer_, static_cast<uint32_t>(inAllocLen * sizeof(half)));
}

template <typename T>
__aicore__ inline void LessEqual<T>::CopyIn(int64_t progress, int64_t currentNum)
{
    LocalTensor<T> x1Local = inputQueueX1.AllocTensor<T>();
    LocalTensor<T> x2Local = inputQueueX2.AllocTensor<T>();
    // DataCopy 按元素个数拷贝，要求 32 字节对齐；尾部向上取整到整块
    // （仅末核尾部会多读不足 32 字节，位于设备内存 512 字节对齐的分配余量内）
    constexpr int64_t blockElems = 32 / sizeof(T);
    int64_t copyNum = ((currentNum + blockElems - 1) / blockElems) * blockElems;
    int32_t offset = static_cast<int32_t>(progress * ubLength_);
    DataCopy(x1Local, inputGMX1[offset], static_cast<uint32_t>(copyNum));
    DataCopy(x2Local, inputGMX2[offset], static_cast<uint32_t>(copyNum));
    inputQueueX1.EnQue(x1Local);
    inputQueueX2.EnQue(x2Local);
}

template <typename T>
__aicore__ inline void LessEqual<T>::Compute(int64_t currentNum)
{
    LocalTensor<T> x1Local = inputQueueX1.DeQue<T>();
    LocalTensor<T> x2Local = inputQueueX2.DeQue<T>();
    LocalTensor<int8_t> yLocal = outputQueueY.AllocTensor<int8_t>();

    // Compare/Select 要求元素数按 256 字节对齐
    constexpr int64_t computeAlignElems = COMPUTE_ALIGN_BYTES / sizeof(T);
    int64_t computeNum = ((currentNum + computeAlignElems - 1) / computeAlignElems) * computeAlignElems;
    const uint32_t calCount = static_cast<uint32_t>(computeNum);

    // 对齐放大后的尾部元素在 buffer 中未被 CopyIn 写入（未初始化/尾块补齐），
    // 必须先填充确定值，避免参与比较容易出脏结果；结果只取前 currentNum 个，填充值不影响正确性。
    if (computeNum > currentNum) {
        int64_t padNum = computeNum - currentNum;
        AscendC::Duplicate<T>(x1Local[currentNum], static_cast<T>(0), static_cast<uint32_t>(padNum));
        AscendC::Duplicate<T>(x2Local[currentNum], static_cast<T>(0), static_cast<uint32_t>(padNum));
    }

    // 1) 逐元素比较生成掩码：mask = (x1 <= x2)，写入 1 字节/元素的 uint8 区域
    AscendC::Compare(yLocal, x1Local, x2Local, AscendC::CMPMODE::LE, calCount);

    // 2) 构造真值向量（全 1），复用 x1 缓冲（Compare 已消费完 x1）
    AscendC::Duplicate<T>(x1Local, static_cast<T>(1), calCount);

    // 3) 按掩码选择：mask 为真取 1，否则取标量 0，结果回写 x1Local
    AscendC::Select(x1Local, yLocal, x1Local, static_cast<T>(0),
                    AscendC::SELMODE::VSEL_TENSOR_SCALAR_MODE, calCount);

    // 4) 转成输出类型：CANN 的 Cast 不支持 T 直接转 int8，按官方 less 算子的分支处理
    if constexpr (std::is_same_v<T, half>) {
        // fp16 路径：half 直接转 int8（不做 half->half 的空转）
        AscendC::Cast(yLocal, x1Local, AscendC::RoundMode::CAST_NONE, calCount);
    } else {
        // fp32 路径：float -> half -> int8，需 half 中转缓冲
        LocalTensor<half> tmpLocal = tmpBuffer_.Get<half>();
        AscendC::Cast(tmpLocal, x1Local, AscendC::RoundMode::CAST_NONE, calCount);
        AscendC::Cast(yLocal, tmpLocal, AscendC::RoundMode::CAST_NONE, calCount);
    }

    outputQueueY.EnQue(yLocal);
    inputQueueX1.FreeTensor(x1Local);
    inputQueueX2.FreeTensor(x2Local);
}

template <typename T>
__aicore__ inline void LessEqual<T>::CopyOut(int64_t progress, int64_t currentNum)
{
    LocalTensor<int8_t> yLocal = outputQueueY.DeQue<int8_t>();
    // 输出 1 字节/元素，按 32 字节块取整拷贝（Bound 对齐同理）
    constexpr int64_t blockElems = 32;
    int64_t copyNum = ((currentNum + blockElems - 1) / blockElems) * blockElems;
    DataCopy(outputGMY[static_cast<int32_t>(progress * ubLength_)], yLocal,
             static_cast<uint32_t>(copyNum));
    outputQueueY.FreeTensor(yLocal);
}

template <typename T>
__aicore__ inline void LessEqual<T>::Process()
{
    if ((blockLength_ <= 0) || (ubLength_ <= 0)) {
        return;
    }
    // 三段式流水 + 双缓冲：MTE2/Vector/MTE3 跨迭代并行
    int64_t loopCount = (blockLength_ + ubLength_ - 1) / ubLength_;
    for (int64_t progress = 0; progress < loopCount; progress++) {
        int64_t currentNum = blockLength_ - progress * ubLength_;
        currentNum = (currentNum > ubLength_) ? ubLength_ : currentNum;
        CopyIn(progress, currentNum);
        Compute(currentNum);
        CopyOut(progress, currentNum);
    }
}

} // namespace NsLessEqual
#endif // LESSEQUAL_H
