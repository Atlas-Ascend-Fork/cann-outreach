/*!
 * \file abs.h
 * \brief Abs 算子 Kernel 实现
 *
 * 赛题固定输入规模为 8 * 2048。Host 侧按 AIV 核数切分，
 * 每个 Block 处理一个连续分片；UB 中只保留一份输入和一份输出，
 * 避免小算子使用双缓冲带来的额外 UB 占用和队列开销。
 */

#ifndef ABS_H
#define ABS_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "abs_tiling_data.h"
#include "abs_tiling_key.h"

namespace NsAbs {

using namespace AscendC;

// 本题每个 Block 只需要一个 tile。Host 侧按实际 AIV 核数切分，
// 每个 Block 一次搬入、一次 Abs、一次搬出即可完成。
constexpr int32_t BUFFER_NUM = 1;

template <typename T>
class Abs {
public:
    __aicore__ inline Abs() {}

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, const AbsTilingData* tilingData);
    __aicore__ inline void Process();

private:
    __aicore__ inline void CopyIn(int64_t progress, int64_t currentNum);
    __aicore__ inline void Compute(int64_t currentNum);
    __aicore__ inline void CopyOut(int64_t progress, int64_t currentNum);

private:
    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueueX;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outputQueueY;

    GlobalTensor<T> inputGMX;
    GlobalTensor<T> outputGMY;

    int64_t totalNum_ = 0;
    int64_t blockLength_ = 0;
    int64_t ubLength_ = 0;
    int64_t blockNum_ = 0;
};

template <typename T>
__aicore__ inline void Abs<T>::Init(
    GM_ADDR x, GM_ADDR y, const AbsTilingData* tilingData)
{
    totalNum_ = tilingData->totalNum;
    blockLength_ = tilingData->blockFactor;
    ubLength_ = tilingData->ubFactor;

    const int64_t blockOffset =
        static_cast<int64_t>(AscendC::GetBlockIdx()) * blockLength_;
    const int64_t remain = totalNum_ - blockOffset;

    blockNum_ = (remain > 0)
        ? ((remain < blockLength_) ? remain : blockLength_)
        : 0;

    if (blockNum_ <= 0 || ubLength_ <= 0) {
        return;
    }

    // 每个 Block 只访问自己负责的连续区间，避免核间重叠读写。
    inputGMX.SetGlobalBuffer(
        reinterpret_cast<__gm__ T*>(x) + blockOffset, blockNum_);
    outputGMY.SetGlobalBuffer(
        reinterpret_cast<__gm__ T*>(y) + blockOffset, blockNum_);

    // Abs 是单目向量算子，只需要输入、输出两块 UB。
    // BUFFER_NUM=1 对应本题每个 Block 一次处理完的最小调度路径。
    const uint32_t bufferBytes =
        static_cast<uint32_t>(ubLength_ * static_cast<int64_t>(sizeof(T)));
    pipe.InitBuffer(inputQueueX, BUFFER_NUM, bufferBytes);
    pipe.InitBuffer(outputQueueY, BUFFER_NUM, bufferBytes);
}

template <typename T>
__aicore__ inline void Abs<T>::CopyIn(
    int64_t progress, int64_t currentNum)
{
    LocalTensor<T> xLocal = inputQueueX.AllocTensor<T>();
    AscendC::DataCopy(
        xLocal,
        inputGMX[progress * ubLength_],
        static_cast<uint32_t>(currentNum));
    inputQueueX.EnQue(xLocal);
}

template <typename T>
__aicore__ inline void Abs<T>::Compute(int64_t currentNum)
{
    LocalTensor<T> xLocal = inputQueueX.DeQue<T>();
    LocalTensor<T> yLocal = outputQueueY.AllocTensor<T>();

    // 使用昇腾向量单目 Abs 指令，直接在原数据精度下计算。
    AscendC::Abs(
        yLocal,
        xLocal,
        static_cast<int32_t>(currentNum));

    outputQueueY.EnQue<T>(yLocal);
    inputQueueX.FreeTensor(xLocal);
}

template <typename T>
__aicore__ inline void Abs<T>::CopyOut(
    int64_t progress, int64_t currentNum)
{
    LocalTensor<T> yLocal = outputQueueY.DeQue<T>();
    AscendC::DataCopy(
        outputGMY[progress * ubLength_],
        yLocal,
        static_cast<uint32_t>(currentNum));
    outputQueueY.FreeTensor(yLocal);
}

template <typename T>
__aicore__ inline void Abs<T>::Process()
{
    if (blockNum_ <= 0 || ubLength_ <= 0) {
        return;
    }

    // 本题的常规路径：每个 Block 的数据完整落在一个 UB tile 内。
    // 直接执行三阶段，省去循环计数与循环分支。
    if (blockNum_ <= ubLength_) {
        CopyIn(0, blockNum_);
        Compute(blockNum_);
        CopyOut(0, blockNum_);
        return;
    }

    // 兼容未来扩展到更大输入时，一个 Block 需要分多个 tile 的情况。
    const int64_t loopCount =
        (blockNum_ + ubLength_ - 1) / ubLength_;

    for (int64_t progress = 0; progress < loopCount; ++progress) {
        const int64_t offset = progress * ubLength_;
        const int64_t remain = blockNum_ - offset;
        const int64_t currentNum =
            (remain < ubLength_) ? remain : ubLength_;

        CopyIn(progress, currentNum);
        Compute(currentNum);
        CopyOut(progress, currentNum);
    }
}

} // namespace NsAbs

#endif // ABS_H
