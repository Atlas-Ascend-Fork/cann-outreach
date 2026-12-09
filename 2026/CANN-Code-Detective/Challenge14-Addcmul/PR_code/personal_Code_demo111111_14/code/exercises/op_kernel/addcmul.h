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
constexpr int64_t BLOCK_BYTES = 32; // GM/UB 搬运的对齐粒度
constexpr int64_t HALF_TYPE_SIZE = 2;
constexpr int64_t FLOAT_TYPE_SIZE = 4;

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

    // float 域计算：dst = src0 + value * src1 * src2（src1 会被原地复用为中间结果）
    __aicore__ inline void ComputeFloat(const LocalTensor<float>& src0, const LocalTensor<float>& src1,
                                        const LocalTensor<float>& src2, const LocalTensor<float>& dst,
                                        int64_t count);
    __aicore__ inline int64_t AlignUp(int64_t value, int64_t align)
    {
        return (value + align - 1) / align * align;
    }

private:
    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueueIn;
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueueX1;
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueueX2;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outputQueueY;

    // 仅 half 分支使用：input/x1/x2 升到 float 后参与计算，结果再降回 half
    TBuf<TPosition::VECCALC> floatBufIn;
    TBuf<TPosition::VECCALC> floatBufX1;
    TBuf<TPosition::VECCALC> floatBufX2;
    TBuf<TPosition::VECCALC> floatBufY;

    GlobalTensor<T> inputGMIn;
    GlobalTensor<T> inputGMX1;
    GlobalTensor<T> inputGMX2;
    GlobalTensor<T> outputGMY;

    int64_t blockLength_ = 0;
    int64_t ubLength_ = 0;
    int64_t alignElems_ = 1;
    float value_ = ADDCMUL_DEFAULT_VALUE;
};

template <typename T>
__aicore__ inline void Addcmul<T>::Init(GM_ADDR input, GM_ADDR x1, GM_ADDR x2, GM_ADDR y,
                                        const AddcmulTilingData* tilingData)
{
    alignElems_ = BLOCK_BYTES / static_cast<int64_t>(sizeof(T));
    // 兼容只填写了前三个字段的 CPU kernel UT fixture（未下发属性时使用默认 value）
    value_ = (tilingData->valueTag == ADDCMUL_VALUE_TAG) ? tilingData->value : ADDCMUL_DEFAULT_VALUE;

    blockLength_ = 0;
    ubLength_ = (tilingData->ubFactor > 0) ? tilingData->ubFactor : tilingData->blockFactor;
    if (ubLength_ <= 0) {
        ubLength_ = alignElems_;
    }

    const int64_t blockIdx = static_cast<int64_t>(GetBlockIdx());
    const int64_t offset = blockIdx * tilingData->blockFactor;
    if (offset >= tilingData->totalNum) {
        return; // 多余的核空跑
    }
    const int64_t remain = tilingData->totalNum - offset;
    blockLength_ = (remain < tilingData->blockFactor) ? remain : tilingData->blockFactor;
    if (blockLength_ <= 0) {
        return;
    }
    if (ubLength_ > blockLength_) {
        ubLength_ = AlignUp(blockLength_, alignElems_);
    }
    if (ubLength_ < alignElems_) {
        ubLength_ = alignElems_;
    }
    ubLength_ = AlignUp(ubLength_, alignElems_);

    // 每个核只看自己那一段，起始地址天然 32B 对齐（blockFactor 已对齐）；
    // 声明长度按对齐长度取，兼容尾块按对齐长度搬入
    const int64_t gmLength = AlignUp(blockLength_, alignElems_);
    inputGMIn.SetGlobalBuffer((__gm__ T*)input + offset, gmLength);
    inputGMX1.SetGlobalBuffer((__gm__ T*)x1 + offset, gmLength);
    inputGMX2.SetGlobalBuffer((__gm__ T*)x2 + offset, gmLength);
    outputGMY.SetGlobalBuffer((__gm__ T*)y + offset, gmLength);

    const uint32_t bufferBytes = static_cast<uint32_t>(ubLength_ * static_cast<int64_t>(sizeof(T)));
    pipe.InitBuffer(inputQueueIn, BUFFER_NUM, bufferBytes);
    pipe.InitBuffer(inputQueueX1, BUFFER_NUM, bufferBytes);
    pipe.InitBuffer(inputQueueX2, BUFFER_NUM, bufferBytes);
    pipe.InitBuffer(outputQueueY, BUFFER_NUM, bufferBytes);
    if constexpr (static_cast<int64_t>(sizeof(T)) == HALF_TYPE_SIZE) {
        // half 直接在低精度上乘加误差较大，统一升到 float 计算
        const uint32_t floatBytes = static_cast<uint32_t>(ubLength_ * FLOAT_TYPE_SIZE);
        pipe.InitBuffer(floatBufIn, floatBytes);
        pipe.InitBuffer(floatBufX1, floatBytes);
        pipe.InitBuffer(floatBufX2, floatBytes);
        pipe.InitBuffer(floatBufY, floatBytes);
    }
}

template <typename T>
__aicore__ inline void Addcmul<T>::CopyIn(int64_t progress, int64_t currentNum)
{
    LocalTensor<T> inLocal = inputQueueIn.AllocTensor<T>();
    LocalTensor<T> x1Local = inputQueueX1.AllocTensor<T>();
    LocalTensor<T> x2Local = inputQueueX2.AllocTensor<T>();
    const int64_t offset = progress * ubLength_;
    // 按 32B 对齐长度搬入；尾部多读的元素只参与计算，不会被写回 GM
    const int64_t copyNum = AlignUp(currentNum, alignElems_);
    DataCopy(inLocal, inputGMIn[offset], static_cast<uint32_t>(copyNum));
    DataCopy(x1Local, inputGMX1[offset], static_cast<uint32_t>(copyNum));
    DataCopy(x2Local, inputGMX2[offset], static_cast<uint32_t>(copyNum));
    inputQueueIn.EnQue(inLocal);
    inputQueueX1.EnQue(x1Local);
    inputQueueX2.EnQue(x2Local);
}

template <typename T>
__aicore__ inline void Addcmul<T>::ComputeFloat(const LocalTensor<float>& src0, const LocalTensor<float>& src1,
                                                const LocalTensor<float>& src2, const LocalTensor<float>& dst,
                                                int64_t count)
{
    const int32_t n = static_cast<int32_t>(count);
    // src1 = x1 * x2
    Mul(src1, src1, src2, n);
    // src1 = value * x1 * x2
    Muls(src1, src1, value_, n);
    // dst = input + value * x1 * x2
    Add(dst, src0, src1, n);
}

template <typename T>
__aicore__ inline void Addcmul<T>::Compute(int64_t currentNum)
{
    const int64_t count = AlignUp(currentNum, alignElems_);
    LocalTensor<T> inLocal = inputQueueIn.DeQue<T>();
    LocalTensor<T> x1Local = inputQueueX1.DeQue<T>();
    LocalTensor<T> x2Local = inputQueueX2.DeQue<T>();
    LocalTensor<T> yLocal = outputQueueY.AllocTensor<T>();

    if constexpr (static_cast<int64_t>(sizeof(T)) == HALF_TYPE_SIZE) {
        LocalTensor<float> inFloat = floatBufIn.Get<float>();
        LocalTensor<float> x1Float = floatBufX1.Get<float>();
        LocalTensor<float> x2Float = floatBufX2.Get<float>();
        LocalTensor<float> yFloat = floatBufY.Get<float>();
        Cast(inFloat, inLocal, AscendC::RoundMode::CAST_NONE, static_cast<int32_t>(count));
        Cast(x1Float, x1Local, AscendC::RoundMode::CAST_NONE, static_cast<int32_t>(count));
        Cast(x2Float, x2Local, AscendC::RoundMode::CAST_NONE, static_cast<int32_t>(count));
        ComputeFloat(inFloat, x1Float, x2Float, yFloat, count);
        Cast(yLocal, yFloat, AscendC::RoundMode::CAST_RINT, static_cast<int32_t>(count));
    } else {
        // T == float：直接复用输入/输出缓冲，无需额外 UB 空间
        ComputeFloat(inLocal, x1Local, x2Local, yLocal, count);
    }

    outputQueueY.EnQue(yLocal);
    inputQueueIn.FreeTensor(inLocal);
    inputQueueX1.FreeTensor(x1Local);
    inputQueueX2.FreeTensor(x2Local);
}

template <typename T>
__aicore__ inline void Addcmul<T>::CopyOut(int64_t progress, int64_t currentNum)
{
    LocalTensor<T> yLocal = outputQueueY.DeQue<T>();
    const int64_t offset = progress * ubLength_;
    // 只写回有效元素，避免越界污染输出张量尾部
    DataCopy(outputGMY[offset], yLocal, static_cast<uint32_t>(currentNum));
    outputQueueY.FreeTensor(yLocal);
}

template <typename T>
__aicore__ inline void Addcmul<T>::Process()
{
    if (blockLength_ <= 0) {
        return;
    }
    const int64_t loopCount = (blockLength_ + ubLength_ - 1) / ubLength_;
    for (int64_t progress = 0; progress < loopCount; ++progress) {
        const int64_t remain = blockLength_ - progress * ubLength_;
        const int64_t currentNum = (remain < ubLength_) ? remain : ubLength_;
        CopyIn(progress, currentNum);
        Compute(currentNum);
        CopyOut(progress, currentNum);
    }
}

} // namespace NsAddcmul
#endif // ADDCMUL_H
