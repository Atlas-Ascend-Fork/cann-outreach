/*!
 * \file less_equal.h
 * \brief LessEqual 算子 kernel 实现
 *
 * 输入支持 half / float，输出为 1 byte bool（0/1）。
 * Compare 生成压缩比较掩码，Select 将掩码展开为 0/1，
 * 最后 Cast 到 uint8_t 写回 bool 输出张量。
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
constexpr uint32_t COMPARE_VECTOR_BYTES = 256;
constexpr uint32_t CMP_MASK_BUFFER_BYTES = 128;
constexpr int64_t MAX_TILE_ELEMENTS = 2048;

template <typename T>
class LessEqual {
public:
    __aicore__ inline LessEqual(){};

    __aicore__ inline void Init(
        GM_ADDR x1, GM_ADDR x2, GM_ADDR y, const LessEqualTilingData* tilingData);
    __aicore__ inline void Process();

private:
    __aicore__ inline void CopyIn(int64_t progress, int64_t currentNum);
    __aicore__ inline void Compute(int64_t currentNum);
    __aicore__ inline void CopyOut(int64_t progress, int64_t currentNum);

    __aicore__ inline void CopyInOne(
        const LocalTensor<T>& dst, const GlobalTensor<T>& src,
        int64_t offset, int64_t count);
    __aicore__ inline void CopyOutOne(
        const LocalTensor<uint8_t>& src, const GlobalTensor<uint8_t>& dst,
        int64_t offset, int64_t count);

private:
    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueueX1;
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueueX2;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outputQueueY;

    // Select 的输入/输出使用 half，避免 float -> uint8 转换路径的型号差异。
    // 0/1 可由 half 精确表示，再统一 Cast 为 uint8_t。
    TBuf<QuePosition::VECCALC> selectBuffer;
    TBuf<QuePosition::VECCALC> trueValueBuffer;
    TBuf<QuePosition::VECCALC> compareMaskBuffer;

    GlobalTensor<T> inputGMX1;
    GlobalTensor<T> inputGMX2;
    GlobalTensor<uint8_t> outputGMY;

    int64_t totalNum_ = 0;
    int64_t blockOffset_ = 0;
    int64_t blockLength_ = 0;
    int64_t ubLength_ = 0;
};

template <typename T>
__aicore__ inline void LessEqual<T>::Init(
    GM_ADDR x1, GM_ADDR x2, GM_ADDR y, const LessEqualTilingData* tilingData)
{
    inputGMX1.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x1));
    inputGMX2.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x2));
    outputGMY.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(y));

    totalNum_ = tilingData->totalNum;
    const int64_t blockFactor = (tilingData->blockFactor > 0) ? tilingData->blockFactor : 1;
    blockOffset_ = static_cast<int64_t>(GetBlockIdx()) * blockFactor;
    blockLength_ = (blockOffset_ < totalNum_) ?
        ((totalNum_ - blockOffset_ < blockFactor) ? totalNum_ - blockOffset_ : blockFactor) : 0;

    if (blockLength_ <= 0) {
        return;
    }

    constexpr int64_t compareElements = COMPARE_VECTOR_BYTES / sizeof(T);
    int64_t requestedUbLength = tilingData->ubFactor;
    if (requestedUbLength <= 0) {
        requestedUbLength = compareElements;
    }

    // 限制单个 tile 的 UB 占用。输入双缓冲、输出双缓冲、Select 临时区
    // 以及 Compare mask 均计入；2048 个元素远低于 910B 的 UB 容量。
    if (requestedUbLength > MAX_TILE_ELEMENTS) {
        requestedUbLength = MAX_TILE_ELEMENTS;
    }
    if (requestedUbLength < compareElements) {
        requestedUbLength = compareElements;
    }
    requestedUbLength =
        ((requestedUbLength + compareElements - 1) / compareElements) * compareElements;
    if (requestedUbLength > MAX_TILE_ELEMENTS) {
        requestedUbLength = MAX_TILE_ELEMENTS;
    }
    ubLength_ = requestedUbLength;

    pipe.InitBuffer(inputQueueX1, BUFFER_NUM, static_cast<uint32_t>(ubLength_ * sizeof(T)));
    pipe.InitBuffer(inputQueueX2, BUFFER_NUM, static_cast<uint32_t>(ubLength_ * sizeof(T)));
    pipe.InitBuffer(outputQueueY, BUFFER_NUM, static_cast<uint32_t>(ubLength_ * sizeof(uint8_t)));

    pipe.InitBuffer(selectBuffer, static_cast<uint32_t>(ubLength_ * sizeof(half)));
    pipe.InitBuffer(trueValueBuffer, static_cast<uint32_t>(ubLength_ * sizeof(half)));
    // GetCmpMask 的目标空间至少为 128B。
    pipe.InitBuffer(compareMaskBuffer, CMP_MASK_BUFFER_BYTES);
}

template <typename T>
__aicore__ inline void LessEqual<T>::CopyInOne(
    const LocalTensor<T>& dst, const GlobalTensor<T>& src,
    int64_t offset, int64_t count)
{
    const uint32_t copyBytes = static_cast<uint32_t>(count * sizeof(T));
    if ((copyBytes & 0x1FU) == 0) {
        DataCopy(dst, src[offset], static_cast<uint32_t>(count));
    } else {
        DataCopyExtParams copyParams{1, copyBytes, 0, 0, 0};
        DataCopyPadExtParams<T> padParams{false, 0, 0, 0};
        DataCopyPad(dst, src[offset], copyParams, padParams);
    }
}

template <typename T>
__aicore__ inline void LessEqual<T>::CopyIn(int64_t progress, int64_t currentNum)
{
    LocalTensor<T> x1Local = inputQueueX1.AllocTensor<T>();
    LocalTensor<T> x2Local = inputQueueX2.AllocTensor<T>();

    const int64_t globalOffset = blockOffset_ + progress * ubLength_;
    CopyInOne(x1Local, inputGMX1, globalOffset, currentNum);
    CopyInOne(x2Local, inputGMX2, globalOffset, currentNum);

    inputQueueX1.EnQue(x1Local);
    inputQueueX2.EnQue(x2Local);
}

template <typename T>
__aicore__ inline void LessEqual<T>::Compute(int64_t currentNum)
{
    LocalTensor<T> x1Local = inputQueueX1.DeQue<T>();
    LocalTensor<T> x2Local = inputQueueX2.DeQue<T>();
    LocalTensor<uint8_t> yLocal = outputQueueY.AllocTensor<uint8_t>();

    LocalTensor<half> selectLocal = selectBuffer.Get<half>();
    LocalTensor<half> trueValueLocal = trueValueBuffer.Get<half>();
    LocalTensor<uint8_t> compareMaskLocal = compareMaskBuffer.Get<uint8_t>();

    // Select 在 mask=1 时选择 trueValueLocal（1），mask=0 时选择标量 0。
    Duplicate(trueValueLocal, static_cast<half>(1.0f), static_cast<uint32_t>(currentNum));
    PipeBarrier<PIPE_V>();

    constexpr uint32_t compareElements = COMPARE_VECTOR_BYTES / sizeof(T);
    const BinaryRepeatParams repeatParams = {1, 1, 1, 8, 8, 8};

    // Compare 每条指令处理 256B 输入；float 为 64 个元素，half 为 128 个元素。
    // 尾块通过连续 mask 的 validCount 处理，不读取/写入 tile 之外的数据。
    for (int64_t offset = 0; offset < currentNum; offset += compareElements) {
        const uint32_t validCount = static_cast<uint32_t>(
            (currentNum - offset < compareElements) ? currentNum - offset : compareElements);

        Compare(
            x1Local[offset], x2Local[offset], CMPMODE::LE,
            static_cast<uint64_t>(validCount), repeatParams);
        PipeBarrier<PIPE_V>();

        // Compare 的结果是 bit mask；GetCmpMask 将其取到 UB，供 Select 使用。
        GetCmpMask(compareMaskLocal);
        PipeBarrier<PIPE_V>();

        Select(
            selectLocal[offset],
            compareMaskLocal,
            trueValueLocal[offset],
            static_cast<half>(0.0f),
            SELMODE::VSEL_TENSOR_SCALAR_MODE,
            validCount);
        PipeBarrier<PIPE_V>();

        // 0.0/1.0 可被 half 精确表示，CAST_TRUNC 后正好得到 bool 的 0/1 字节。
        Cast(
            yLocal[offset],
            selectLocal[offset],
            RoundMode::CAST_TRUNC,
            validCount);
    }

    PipeBarrier<PIPE_V>();
    inputQueueX1.FreeTensor(x1Local);
    inputQueueX2.FreeTensor(x2Local);
    outputQueueY.EnQue(yLocal);
}

template <typename T>
__aicore__ inline void LessEqual<T>::CopyOutOne(
    const LocalTensor<uint8_t>& src, const GlobalTensor<uint8_t>& dst,
    int64_t offset, int64_t count)
{
    const uint32_t copyBytes = static_cast<uint32_t>(count);
    if ((copyBytes & 0x1FU) == 0) {
        DataCopy(dst[offset], src, copyBytes);
    } else {
        DataCopyExtParams copyParams{1, copyBytes, 0, 0, 0};
        DataCopyPad(dst[offset], src, copyParams);
    }
}

template <typename T>
__aicore__ inline void LessEqual<T>::CopyOut(int64_t progress, int64_t currentNum)
{
    LocalTensor<uint8_t> yLocal = outputQueueY.DeQue<uint8_t>();
    const int64_t globalOffset = blockOffset_ + progress * ubLength_;
    CopyOutOne(yLocal, outputGMY, globalOffset, currentNum);
    outputQueueY.FreeTensor(yLocal);
}

template <typename T>
__aicore__ inline void LessEqual<T>::Process()
{
    if (blockLength_ <= 0 || ubLength_ <= 0) {
        return;
    }

    const int64_t loopCount = (blockLength_ + ubLength_ - 1) / ubLength_;
    const int64_t firstNum = (blockLength_ < ubLength_) ? blockLength_ : ubLength_;
    CopyIn(0, firstNum);

    // 双缓冲调度：当前 tile 计算完成后，先预取下一 tile，再搬出当前结果，
    // 使 MTE2 与 MTE3 有机会并行工作。
    for (int64_t progress = 0; progress < loopCount; ++progress) {
        const int64_t currentNum = (blockLength_ - progress * ubLength_ < ubLength_) ?
            blockLength_ - progress * ubLength_ : ubLength_;

        Compute(currentNum);

        if (progress + 1 < loopCount) {
            const int64_t nextNum =
                (blockLength_ - (progress + 1) * ubLength_ < ubLength_) ?
                blockLength_ - (progress + 1) * ubLength_ : ubLength_;
            CopyIn(progress + 1, nextNum);
        }

        CopyOut(progress, currentNum);
    }
}

} // namespace NsLessEqual
#endif // LESSEQUAL_H
