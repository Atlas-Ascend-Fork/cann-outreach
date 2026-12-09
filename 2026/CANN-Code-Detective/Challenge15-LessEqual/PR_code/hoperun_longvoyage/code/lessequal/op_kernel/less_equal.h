/*!
 * \file less_equal.h
 * \brief LessEqual 算子 kernel 类定义
 *
 * y = (x1 <= x2)，输出为 bool（1 字节/元素）。
 * kernel 侧数据通路：Compare（生成按位掩码）-> Select（掩码转 1.0/0.0）
 * -> Cast（half 转 uint8），完成“比较结果 -> bool 字节”的转换。
 */

#ifndef LESSEQUAL_H
#define LESSEQUAL_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "less_equal_tiling_data.h"
#include "less_equal_tiling_key.h"

namespace NsLessEqual {

using namespace AscendC;

constexpr int32_t BUFFER_NUM = 2; // 每队列 buffer 块数（双缓冲）

// Compare 的输入每 repeat 处理 256Byte，输出 256bit 掩码；
constexpr int64_t REPEAT_ELEM = 128;
// 掩码 buffer 按 32Byte 对齐
constexpr int64_t MASK_ALIGN_BYTES = 32;

__aicore__ inline int64_t AlignUpInt(int64_t value, int64_t align)
{
    return (value + align - 1) / align * align;
}

template <typename T>
class LessEqual {
public:
    __aicore__ inline LessEqual(){};

    __aicore__ inline void Init(GM_ADDR x1, GM_ADDR x2, GM_ADDR y, const LessEqualTilingData* tilingData);
    __aicore__ inline void Process();

private:
    __aicore__ inline void CopyIn(int64_t offset, int64_t currentNum);
    __aicore__ inline void CopyOut(int64_t offset, int64_t currentNum);
    __aicore__ inline void Compute(int64_t currentNum);

private:
    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueueX1;
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueueX2;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outputQueueY;

    // Compare 输出的按位掩码（每 8 个元素 1Byte）
    TBuf<TPosition::VECCALC> maskBuf_;
    // Select 的临时结果（half 的 1.0 / 0.0）
    TBuf<TPosition::VECCALC> selBuf_;
    // Select 的两个常量张量：全 1 与全 0
    TBuf<TPosition::VECCALC> onesBuf_;
    TBuf<TPosition::VECCALC> zerosBuf_;

    GlobalTensor<T> inputGMX1;
    GlobalTensor<T> inputGMX2;
    GlobalTensor<uint8_t> outputGMY;

    int64_t blockLength_ = 0; // 本核实际处理的元素数
    int64_t ubLength_ = 0;    // 每次 UB 循环处理的元素数
};

template <typename T>
__aicore__ inline void LessEqual<T>::Init(GM_ADDR x1, GM_ADDR x2, GM_ADDR y, const LessEqualTilingData* tilingData)
{
    const int64_t totalNum = tilingData->totalNum;
    const int64_t blockFactor = tilingData->blockFactor;
    ubLength_ = tilingData->ubFactor > 0 ? tilingData->ubFactor : REPEAT_ELEM;

    const int64_t blockIdx = static_cast<int64_t>(GetBlockIdx());
    const int64_t offset = blockIdx * blockFactor;
    const int64_t left = totalNum - offset;
    if (left <= 0) {
        blockLength_ = 0;
    } else {
        blockLength_ = left < blockFactor ? left : blockFactor;
    }

    inputGMX1.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x1) + offset, blockFactor);
    inputGMX2.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x2) + offset, blockFactor);
    outputGMY.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(y) + offset, blockFactor);

    pipe.InitBuffer(inputQueueX1, BUFFER_NUM, static_cast<uint32_t>(ubLength_ * static_cast<int64_t>(sizeof(T))));
    pipe.InitBuffer(inputQueueX2, BUFFER_NUM, static_cast<uint32_t>(ubLength_ * static_cast<int64_t>(sizeof(T))));
    pipe.InitBuffer(outputQueueY, BUFFER_NUM, static_cast<uint32_t>(ubLength_));

    const int64_t maskBytes = AlignUpInt((ubLength_ + 7) / 8, MASK_ALIGN_BYTES);
    pipe.InitBuffer(maskBuf_, static_cast<uint32_t>(maskBytes));
    pipe.InitBuffer(selBuf_, static_cast<uint32_t>(ubLength_ * static_cast<int64_t>(sizeof(half))));
    pipe.InitBuffer(onesBuf_, static_cast<uint32_t>(ubLength_ * static_cast<int64_t>(sizeof(half))));
    pipe.InitBuffer(zerosBuf_, static_cast<uint32_t>(ubLength_ * static_cast<int64_t>(sizeof(half))));

    if (blockLength_ > 0) {
        LocalTensor<half> onesLocal = onesBuf_.Get<half>();
        LocalTensor<half> zerosLocal = zerosBuf_.Get<half>();
        Duplicate(onesLocal, static_cast<half>(1.0), static_cast<int32_t>(ubLength_));
        Duplicate(zerosLocal, static_cast<half>(0.0), static_cast<int32_t>(ubLength_));
    }
}

template <typename T>
__aicore__ inline void LessEqual<T>::CopyIn(int64_t offset, int64_t currentNum)
{
    LocalTensor<T> x1Local = inputQueueX1.AllocTensor<T>();
    LocalTensor<T> x2Local = inputQueueX2.AllocTensor<T>();

    DataCopyExtParams copyParams{1, static_cast<uint32_t>(currentNum * static_cast<int64_t>(sizeof(T))), 0, 0, 0};
    DataCopyPadExtParams<T> padParams{false, 0, 0, static_cast<T>(0)};
    DataCopyPad(x1Local, inputGMX1[offset], copyParams, padParams);
    DataCopyPad(x2Local, inputGMX2[offset], copyParams, padParams);

    inputQueueX1.EnQue(x1Local);
    inputQueueX2.EnQue(x2Local);
}

template <typename T>
__aicore__ inline void LessEqual<T>::Compute(int64_t currentNum)
{
    LocalTensor<T> x1Local = inputQueueX1.DeQue<T>();
    LocalTensor<T> x2Local = inputQueueX2.DeQue<T>();
    LocalTensor<uint8_t> yLocal = outputQueueY.AllocTensor<uint8_t>();
    LocalTensor<uint8_t> maskLocal = maskBuf_.Get<uint8_t>();
    LocalTensor<half> selLocal = selBuf_.Get<half>();
    LocalTensor<half> onesLocal = onesBuf_.Get<half>();
    LocalTensor<half> zerosLocal = zerosBuf_.Get<half>();

    const uint32_t calCount = static_cast<uint32_t>(AlignUpInt(currentNum, REPEAT_ELEM));
    Compare(maskLocal, x1Local, x2Local, CMPMODE::LE, calCount);
    Select(selLocal, maskLocal, onesLocal, zerosLocal, SELMODE::VSEL_TENSOR_TENSOR_MODE, calCount);
    Cast(yLocal, selLocal, RoundMode::CAST_NONE, calCount);

    outputQueueY.EnQue<uint8_t>(yLocal);
    inputQueueX1.FreeTensor(x1Local);
    inputQueueX2.FreeTensor(x2Local);
}

template <typename T>
__aicore__ inline void LessEqual<T>::CopyOut(int64_t offset, int64_t currentNum)
{
    LocalTensor<uint8_t> yLocal = outputQueueY.DeQue<uint8_t>();

    DataCopyExtParams copyParams{1, static_cast<uint32_t>(currentNum), 0, 0, 0};
    DataCopyPad(outputGMY[offset], yLocal, copyParams);

    outputQueueY.FreeTensor(yLocal);
}

template <typename T>
__aicore__ inline void LessEqual<T>::Process()
{
    if (blockLength_ <= 0) {
        return;
    }
    const int64_t loopCount = (blockLength_ + ubLength_ - 1) / ubLength_;
    for (int64_t i = 0; i < loopCount; ++i) {
        const int64_t offset = i * ubLength_;
        int64_t currentNum = blockLength_ - offset;
        if (currentNum > ubLength_) {
            currentNum = ubLength_;
        }
        CopyIn(offset, currentNum);
        Compute(currentNum);
        CopyOut(offset, currentNum);
    }
}

} // namespace NsLessEqual
#endif // LESSEQUAL_H
