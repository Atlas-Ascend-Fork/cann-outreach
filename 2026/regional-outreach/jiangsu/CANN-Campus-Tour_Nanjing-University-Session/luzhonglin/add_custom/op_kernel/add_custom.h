/**
 * @file add_custom.h
 * @brief add_custom 的 Ascend C Kernel 实现。
 *
 * 对两个 float16、ND 格式、二维 [N2, N1] 的输入张量执行逐元素加法：
 *     z = x + y
 *
 * 实现要点：
 *   1. 多核切分：余数分摊到前 remainder 个核，保证每个元素恰好处理一次；
 *   2. 核内分块：固定 tileLength，最后一块按实际剩余长度处理；
 *   3. 使用 DataCopyPad 支持非 32 字节对齐的尾块搬运；
 *   4. 输入、输出队列均使用双缓冲，组织 CopyIn → Compute → CopyOut 流水。
 */
#ifndef ADD_CUSTOM_KERNEL_H
#define ADD_CUSTOM_KERNEL_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"

#include "add_custom_tiling_data.h"
#include "add_custom_tiling_key.h"

namespace NsAddCustom {

using namespace AscendC;

constexpr int32_t BUFFER_NUM = 2;

template <typename T>
class AddCustomKernel {
public:
    __aicore__ inline AddCustomKernel() {}

    __aicore__ inline void Init(
        GM_ADDR x,
        GM_ADDR y,
        GM_ADDR z,
        const AddCustomTilingData *tilingData)
    {
        totalLength_ = tilingData->totalLength;
        tileLength_ = tilingData->tileLength;

        const uint32_t coreCount = static_cast<uint32_t>(GetBlockNum());
        const uint32_t coreIndex = static_cast<uint32_t>(GetBlockIdx());
        if (coreCount == 0U || coreIndex >= coreCount) {
            return;
        }

        const uint32_t baseLength = totalLength_ / coreCount;
        const uint32_t remainder = totalLength_ % coreCount;
        if (coreIndex < remainder) {
            blockStart_ = coreIndex * (baseLength + 1U);
            blockLength_ = baseLength + 1U;
        } else {
            blockStart_ = remainder * (baseLength + 1U) +
                          (coreIndex - remainder) * baseLength;
            blockLength_ = baseLength;
        }

        inputGmX_.SetGlobalBuffer(
            reinterpret_cast<__gm__ T *>(x) + blockStart_, blockLength_);
        inputGmY_.SetGlobalBuffer(
            reinterpret_cast<__gm__ T *>(y) + blockStart_, blockLength_);
        outputGmZ_.SetGlobalBuffer(
            reinterpret_cast<__gm__ T *>(z) + blockStart_, blockLength_);

        pipe_.InitBuffer(inputQueueX_, BUFFER_NUM, tileLength_ * sizeof(T));
        pipe_.InitBuffer(inputQueueY_, BUFFER_NUM, tileLength_ * sizeof(T));
        pipe_.InitBuffer(outputQueueZ_, BUFFER_NUM, tileLength_ * sizeof(T));

        tileCount_ = (blockLength_ + tileLength_ - 1U) / tileLength_;
    }

    __aicore__ inline void Process()
    {
        for (uint32_t tileIndex = 0U; tileIndex < tileCount_; ++tileIndex) {
            const uint32_t currentLength =
                (tileIndex + 1U == tileCount_)
                    ? (blockLength_ - tileIndex * tileLength_)
                    : tileLength_;
            CopyIn(tileIndex, currentLength);
            Compute(currentLength);
            CopyOut(tileIndex, currentLength);
        }
    }

private:
    __aicore__ inline void CopyIn(uint32_t tileIndex, uint32_t currentLength)
    {
        LocalTensor<T> xLocal = inputQueueX_.AllocTensor<T>();
        LocalTensor<T> yLocal = inputQueueY_.AllocTensor<T>();

        DataCopyExtParams copyParams{
            1U,
            static_cast<uint32_t>(currentLength * sizeof(T)),
            0U,
            0U,
            0U};
        DataCopyPadExtParams<T> padParams{false, 0U, 0U, 0U};
        DataCopyPad(
            xLocal,
            inputGmX_[tileIndex * tileLength_],
            copyParams,
            padParams);
        DataCopyPad(
            yLocal,
            inputGmY_[tileIndex * tileLength_],
            copyParams,
            padParams);

        inputQueueX_.EnQue(xLocal);
        inputQueueY_.EnQue(yLocal);
    }

    __aicore__ inline void Compute(uint32_t currentLength)
    {
        LocalTensor<T> xLocal = inputQueueX_.DeQue<T>();
        LocalTensor<T> yLocal = inputQueueY_.DeQue<T>();
        LocalTensor<T> zLocal = outputQueueZ_.AllocTensor<T>();

        AscendC::Add(zLocal, xLocal, yLocal, currentLength);

        outputQueueZ_.EnQue<T>(zLocal);
        inputQueueX_.FreeTensor(xLocal);
        inputQueueY_.FreeTensor(yLocal);
    }

    __aicore__ inline void CopyOut(uint32_t tileIndex, uint32_t currentLength)
    {
        LocalTensor<T> zLocal = outputQueueZ_.DeQue<T>();
        DataCopyExtParams copyParams{
            1U,
            static_cast<uint32_t>(currentLength * sizeof(T)),
            0U,
            0U,
            0U};
        DataCopyPad(outputGmZ_[tileIndex * tileLength_], zLocal, copyParams);
        outputQueueZ_.FreeTensor(zLocal);
    }

private:
    TPipe pipe_;
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueueX_;
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueueY_;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outputQueueZ_;

    GlobalTensor<T> inputGmX_;
    GlobalTensor<T> inputGmY_;
    GlobalTensor<T> outputGmZ_;

    uint32_t totalLength_ = 0U;
    uint32_t tileLength_ = 0U;
    uint32_t blockStart_ = 0U;
    uint32_t blockLength_ = 0U;
    uint32_t tileCount_ = 0U;
};

}  // namespace NsAddCustom

#endif  // ADD_CUSTOM_KERNEL_H
