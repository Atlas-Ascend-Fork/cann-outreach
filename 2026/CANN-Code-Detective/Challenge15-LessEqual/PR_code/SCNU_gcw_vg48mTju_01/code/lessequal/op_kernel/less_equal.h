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

namespace NsLessEqual {

using namespace AscendC;

constexpr int32_t BUFFER_NUM = 2;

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
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueueX;
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueueX2;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outputQueueY;

    // Compare 产生压缩位掩码；Select + Cast 转换为逐元素 0/1 字节。
    TBuf<QuePosition::VECCALC> cmpMaskBuffer;
    TBuf<QuePosition::VECCALC> oneBuffer;
    TBuf<QuePosition::VECCALC> selectedBuffer;

    GlobalTensor<T> inputGMX;
    GlobalTensor<T> inputGMX2;
    GlobalTensor<uint8_t> outputGMY;

    int64_t blockLength_ = 0;
    int64_t ubLength_ = 0;
};

// 使用原始的 TilingData 布局和 schMode 模板，兼容 Kernel UT。
template <typename T>
__aicore__ inline void LessEqual<T>::Init(GM_ADDR x1, GM_ADDR x2, GM_ADDR y, const LessEqualTilingData* tilingData)
{
    const int64_t offset = static_cast<int64_t>(GetBlockIdx()) * tilingData->blockFactor;
    const int64_t remain = tilingData->totalNum - offset;
    blockLength_ = (remain > 0) ?
        ((remain < tilingData->blockFactor) ? remain : tilingData->blockFactor) : 0;
    ubLength_ = tilingData->ubFactor;
    // 旧版单核 UT 直接把 ubFactor 设置为 totalNum，需要限制 UB 占用。
    if (ubLength_ <= 0 || ubLength_ > 1024) {
        ubLength_ = 1024;
    }

    inputGMX.SetGlobalBuffer((__gm__ T*)x1 + offset, blockLength_);
    inputGMX2.SetGlobalBuffer((__gm__ T*)x2 + offset, blockLength_);
    outputGMY.SetGlobalBuffer((__gm__ uint8_t*)y + offset, blockLength_);

    pipe.InitBuffer(inputQueueX, BUFFER_NUM, ubLength_ * sizeof(T));
    pipe.InitBuffer(inputQueueX2, BUFFER_NUM, ubLength_ * sizeof(T));
    pipe.InitBuffer(outputQueueY, BUFFER_NUM, ubLength_ * sizeof(uint8_t));
    pipe.InitBuffer(cmpMaskBuffer, ((ubLength_ + 255) / 256) * 32);
    pipe.InitBuffer(oneBuffer, ubLength_ * sizeof(half));
    pipe.InitBuffer(selectedBuffer, ubLength_ * sizeof(half));
}

template <typename T>
__aicore__ inline void LessEqual<T>::CopyIn(int64_t progress, int64_t currentNum)
{
    LocalTensor<T> x1Local = inputQueueX.AllocTensor<T>();
    LocalTensor<T> x2Local = inputQueueX2.AllocTensor<T>();
    DataCopy(x1Local, inputGMX[progress], static_cast<uint32_t>(currentNum));
    DataCopy(x2Local, inputGMX2[progress], static_cast<uint32_t>(currentNum));
    inputQueueX.EnQue(x1Local);
    inputQueueX2.EnQue(x2Local);
}

template <typename T>
__aicore__ inline void LessEqual<T>::Compute(int64_t currentNum)
{
    LocalTensor<T> x1Local = inputQueueX.DeQue<T>();
    LocalTensor<T> x2Local = inputQueueX2.DeQue<T>();
    LocalTensor<uint8_t> yLocal = outputQueueY.AllocTensor<uint8_t>();
    LocalTensor<uint8_t> maskLocal = cmpMaskBuffer.Get<uint8_t>();
    LocalTensor<half> onesLocal = oneBuffer.Get<half>();
    LocalTensor<half> selectedLocal = selectedBuffer.Get<half>();

    // 比较后每 8 个布尔值被打包成 1 字节掩码。
    Compare(maskLocal, x1Local, x2Local, CMPMODE::LE,
            static_cast<uint32_t>(currentNum));

    // 将掩码展开为 FP16 的 1/0，然后转为 uint8_t（即 bool 的内存表示）。
    Duplicate(onesLocal, static_cast<half>(1.0f), static_cast<uint32_t>(currentNum));
    Select(selectedLocal, maskLocal, onesLocal, static_cast<half>(0.0f),
           SELMODE::VSEL_TENSOR_SCALAR_MODE, static_cast<uint32_t>(currentNum));
    Cast(yLocal, selectedLocal, RoundMode::CAST_NONE,
         static_cast<uint32_t>(currentNum));

    outputQueueY.EnQue(yLocal);
    inputQueueX.FreeTensor(x1Local);
    inputQueueX2.FreeTensor(x2Local);
}

template <typename T>
__aicore__ inline void LessEqual<T>::CopyOut(int64_t progress, int64_t currentNum)
{
    LocalTensor<uint8_t> yLocal = outputQueueY.DeQue<uint8_t>();
    DataCopy(outputGMY[progress], yLocal, static_cast<uint32_t>(currentNum));
    outputQueueY.FreeTensor(yLocal);
}

template <typename T>
__aicore__ inline void LessEqual<T>::Process()
{
    if (blockLength_ <= 0) {
        return;
    }
    for (int64_t offset = 0; offset < blockLength_; offset += ubLength_) {
        const int64_t remaining = blockLength_ - offset;
        const int64_t count = remaining < ubLength_ ? remaining : ubLength_;
        CopyIn(offset, count);
        Compute(count);
        CopyOut(offset, count);
    }
}

} // namespace NsLessEqual
#endif // LESSEQUAL_H
