/*!
 * \file sqrt.h
 * \brief Sqrt 算子 kernel 类定义
 */

#ifndef SQRT_H
#define SQRT_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "sqrt_tiling_data.h"
#include "sqrt_tiling_key.h"

namespace NsSqrt {

using namespace AscendC;

constexpr int32_t BUFFER_NUM = 2;

// 题目固定形状 (8, 2048)：8 个 vector 核，每核 2048 个元素。
// 该形状走无 TPipe 的固定入口，省掉队列初始化与搬运/计算交替的额外同步。
constexpr int64_t FIXED_TOTAL_NUM = 16384;
constexpr uint32_t FIXED_BLOCK_NUM = 8;
constexpr uint32_t FIXED_TILE_NUM = 2048;

template <typename T>
class Sqrt {
public:
    __aicore__ inline Sqrt(){};

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, const SqrtTilingData* tilingData);
    __aicore__ inline void Process();

private:
    __aicore__ inline void CopyIn(int64_t progress, int64_t currentNum);
    __aicore__ inline void CopyOut(int64_t progress, int64_t currentNum);
    __aicore__ inline void Compute(int64_t currentNum);

private:
    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueueX;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outputQueueY;

    GlobalTensor<T> inputGMX;
    GlobalTensor<T> outputGMY;

    int64_t blockLength_ = 0;
    int64_t ubLength_ = 0;
};

// 每个核按 blockFactor 划分，核内再按 ubFactor 分块；队列负责 DMA 与 vector 的同步。
template <typename T>
__aicore__ inline void Sqrt<T>::Init(GM_ADDR x, GM_ADDR y, const SqrtTilingData* tilingData)
{
    if (tilingData->totalNum <= 0 || tilingData->blockFactor <= 0 || tilingData->ubFactor <= 0) {
        return;
    }
    const int64_t offset = static_cast<int64_t>(GetBlockIdx()) * tilingData->blockFactor;
    if (offset >= tilingData->totalNum) {
        return;
    }
    const int64_t remaining = tilingData->totalNum - offset;
    blockLength_ = remaining < tilingData->blockFactor ? remaining : tilingData->blockFactor;
    ubLength_ = tilingData->ubFactor;
    inputGMX.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x) + offset, blockLength_);
    outputGMY.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(y) + offset, blockLength_);
    pipe.InitBuffer(inputQueueX, BUFFER_NUM, ubLength_ * static_cast<int64_t>(sizeof(T)));
    pipe.InitBuffer(outputQueueY, BUFFER_NUM, ubLength_ * static_cast<int64_t>(sizeof(T)));
}

template <typename T>
__aicore__ inline void Sqrt<T>::CopyIn(int64_t progress, int64_t currentNum)
{
    LocalTensor<T> input = inputQueueX.AllocTensor<T>();
    if ((currentNum * static_cast<int64_t>(sizeof(T))) % 32 == 0) {
        DataCopy(input, inputGMX[progress], currentNum);
    } else {
        // 非 32 字节对齐的尾块按字节搬运，避免越界读。
        DataCopyExtParams params{1, static_cast<uint32_t>(currentNum * static_cast<int64_t>(sizeof(T))), 0, 0, 0};
        DataCopyPadExtParams<T> padding{false, 0, 0, 0};
        DataCopyPad(input, inputGMX[progress], params, padding);
    }
    inputQueueX.EnQue(input);
}

template <typename T>
__aicore__ inline void Sqrt<T>::Compute(int64_t currentNum)
{
    LocalTensor<T> input = inputQueueX.DeQue<T>();
    LocalTensor<T> output = outputQueueY.AllocTensor<T>();
    // 题目约定 x >= 0，直接使用硬件开方指令（half/float 均支持）。
    AscendC::Sqrt(output, input, static_cast<int32_t>(currentNum));
    outputQueueY.EnQue(output);
    inputQueueX.FreeTensor(input);
}

template <typename T>
__aicore__ inline void Sqrt<T>::CopyOut(int64_t progress, int64_t currentNum)
{
    LocalTensor<T> output = outputQueueY.DeQue<T>();
    if ((currentNum * static_cast<int64_t>(sizeof(T))) % 32 == 0) {
        DataCopy(outputGMY[progress], output, currentNum);
    } else {
        DataCopyExtParams params{1, static_cast<uint32_t>(currentNum * static_cast<int64_t>(sizeof(T))), 0, 0, 0};
        DataCopyPad(outputGMY[progress], output, params);
    }
    outputQueueY.FreeTensor(output);
}

template <typename T>
__aicore__ inline void Sqrt<T>::Process()
{
    for (int64_t progress = 0; progress < blockLength_;) {
        const int64_t remaining = blockLength_ - progress;
        const int64_t currentNum = remaining < ubLength_ ? remaining : ubLength_;
        CopyIn(progress, currentNum);
        Compute(currentNum);
        CopyOut(progress, currentNum);
        progress += currentNum;
    }
}

// 固定形状快路径：每核一次 2048 元素的搬运 + 开方 + 搬出，显式事件同步。
template <typename T>
__aicore__ inline void RunFixedTile(GM_ADDR x, GM_ADDR y)
{
    const uint32_t block = static_cast<uint32_t>(GetBlockIdx());
    if (block >= FIXED_BLOCK_NUM) {
        return;
    }
    constexpr uint32_t count = FIXED_TILE_NUM;
    const uint32_t offset = block * count;
    GlobalTensor<T> xGm;
    GlobalTensor<T> yGm;
    xGm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x) + offset, count);
    yGm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(y) + offset, count);
    LocalTensor<T> xLocal(TPosition::VECIN, 0, count);
    // 输出区与输入区错开，避免同一 bank 的读写冲突。
    constexpr uint32_t outputGapBytes = sizeof(T) == 2 ? 128 : 256;
    LocalTensor<T> yLocal(TPosition::VECOUT, count * sizeof(T) + outputGapBytes, count);
    // 一次 DataCopy 描述为 8 段相邻 burst；blockLen 以 32 字节为单位。
    constexpr uint16_t bursts = 8;
    static_assert((count * sizeof(T)) % (bursts * 32) == 0, "fixed tile must split into whole bursts");
    const DataCopyParams transfer{bursts, static_cast<uint16_t>(count * sizeof(T) / (bursts * 32)), 0, 0};
    DataCopy(xLocal, xGm, transfer);
    SetFlag<HardEvent::MTE2_V>(0);
    WaitFlag<HardEvent::MTE2_V>(0);
    AscendC::Sqrt(yLocal, xLocal, static_cast<int32_t>(count));
    SetFlag<HardEvent::V_MTE3>(0);
    WaitFlag<HardEvent::V_MTE3>(0);
    DataCopy(yGm, yLocal, transfer);
}

template <typename T>
__aicore__ inline void RunSqrt(GM_ADDR x, GM_ADDR y, const SqrtTilingData* tiling)
{
    if (tiling->totalNum == FIXED_TOTAL_NUM && tiling->blockFactor == FIXED_TILE_NUM &&
        tiling->ubFactor >= FIXED_TILE_NUM) {
        RunFixedTile<T>(x, y);
        return;
    }
    Sqrt<T> op;
    op.Init(x, y, tiling);
    op.Process();
}

} // namespace NsSqrt
#endif // SQRT_H
