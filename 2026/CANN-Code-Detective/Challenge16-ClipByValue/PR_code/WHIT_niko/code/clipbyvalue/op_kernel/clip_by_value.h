/*!
 * \file clip_by_value.h
 * \brief ClipByValue 算子 kernel 类定义
 *
 * 计算公式：y = max(min(x, clip_value_max), clip_value_min)
 * 三输入结构（同挑战 14 的三队列编排），复用 Max/Min 指令完成两次裁剪，无需临时 Tensor
 */

#ifndef CLIP_BY_VALUE_H
#define CLIP_BY_VALUE_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "clip_by_value_tiling_data.h"
#include "clip_by_value_tiling_key.h"

namespace NsClipByValue {

using namespace AscendC;

constexpr int32_t BUFFER_NUM = 1;    // 每队列 buffer 块数（双缓冲）
constexpr int64_t ALIGN_NUM = 32;    // tile 长度按 32 元素对齐，满足 DataCopyPad 的对齐要求

__aicore__ inline int64_t CeilDivI64(int64_t x, int64_t y)
{
    return (y == 0) ? 0 : ((x + y - 1) / y);
}

__aicore__ inline int64_t CeilAlignI64(int64_t x, int64_t y)
{
    return CeilDivI64(x, y) * y;
}

template <typename DT_X>
class ClipByValue {
public:
    __aicore__ inline ClipByValue() {}

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR clipValueMin, GM_ADDR clipValueMax, GM_ADDR y,
                                const ClipByValueTilingData* tilingData)
    {
        // 1. 计算每核处理的数据长度（多核并行）
        blockIdx_ = static_cast<int64_t>(GetBlockIdx());
        blockNum_ = static_cast<int64_t>(GetBlockNum());
        totalLength_ = static_cast<int64_t>(tilingData->totalLength);
        tileNum_ = (tilingData->tileNum == 0) ? 1 : static_cast<int64_t>(tilingData->tileNum);

        // 每核负责的元素数：按核数均分，末核做钳位
        blockLength_ = CeilDivI64(totalLength_, blockNum_);
        blockStart_ = blockIdx_ * blockLength_;
        int64_t remaining = totalLength_ - blockStart_;
        if (remaining < 0) {
            remaining = 0;
        }
        if (blockLength_ > remaining) {
            blockLength_ = remaining;
        }

        // 每个 tile 的元素数：块长按 tileNum 均分后按 ALIGN_NUM 对齐
        tileLength_ = CeilDivI64(blockLength_, tileNum_);
        tileLength_ = CeilAlignI64(tileLength_, ALIGN_NUM);
        if (tileLength_ <= 0) {
            tileLength_ = ALIGN_NUM;
        }

        // 2. 三个输入与一个输出的每核 Global Memory 起始地址（按 blockStart_ 偏移）
        inputGMX_.SetGlobalBuffer((__gm__ DT_X*)x + blockStart_, blockLength_);
        inputGMMin_.SetGlobalBuffer((__gm__ DT_X*)clipValueMin + blockStart_, blockLength_);
        inputGMMax_.SetGlobalBuffer((__gm__ DT_X*)clipValueMax + blockStart_, blockLength_);
        outputGMY_.SetGlobalBuffer((__gm__ DT_X*)y + blockStart_, blockLength_);

        // 3. 三条输入队列 + 一条输出队列分配 UB 内存（每块 tileLength_ 个元素）
        pipe_.InitBuffer(inputQueueX_, BUFFER_NUM, tileLength_ * sizeof(DT_X));
        pipe_.InitBuffer(inputQueueMin_, BUFFER_NUM, tileLength_ * sizeof(DT_X));
        pipe_.InitBuffer(inputQueueMax_, BUFFER_NUM, tileLength_ * sizeof(DT_X));
        pipe_.InitBuffer(outputQueueY_, BUFFER_NUM, tileLength_ * sizeof(DT_X));
    }

    __aicore__ inline void Process()
    {
        if (blockLength_ <= 0) {
            return;
        }
        // 循环次数 = tileNum × BUFFER_NUM（tileLength 已按 BUFFER_NUM 折半）
        int32_t loopCount = static_cast<int32_t>(tileNum_) * BUFFER_NUM;
        for (int32_t i = 0; i < loopCount; i++) {
            currentNum_ = TileCount(i);   // 本 tile 有效元素数，供 Compute 复用
            if (currentNum_ <= 0) {
                continue;
            }
            offset_ = static_cast<int64_t>(i) * tileLength_;
            CopyIn();
            Compute();
            CopyOut();
        }
    }

private:
    // 第 progress 个 tile 的有效元素数
    __aicore__ inline int64_t TileCount(int32_t progress)
    {
        int64_t offset = static_cast<int64_t>(progress) * tileLength_;
        int64_t remaining = blockLength_ - offset;
        if (remaining <= 0) {
            return 0;
        }
        return (remaining < tileLength_) ? remaining : tileLength_;
    }

    __aicore__ inline void CopyIn()
    {
        LocalTensor<DT_X> xLocal = inputQueueX_.AllocTensor<DT_X>();
        LocalTensor<DT_X> minLocal = inputQueueMin_.AllocTensor<DT_X>();
        LocalTensor<DT_X> maxLocal = inputQueueMax_.AllocTensor<DT_X>();

        DataCopyExtParams copyParams{1, static_cast<uint32_t>(currentNum_ * sizeof(DT_X)), 0, 0, 0};
        DataCopyPadExtParams<DT_X> padParams{false, 0, 0, 0};
        DataCopyPad(xLocal, inputGMX_[offset_], copyParams, padParams);
        DataCopyPad(minLocal, inputGMMin_[offset_], copyParams, padParams);
        DataCopyPad(maxLocal, inputGMMax_[offset_], copyParams, padParams);

        inputQueueX_.EnQue(xLocal);
        inputQueueMin_.EnQue(minLocal);
        inputQueueMax_.EnQue(maxLocal);
    }

    __aicore__ inline void Compute()
    {
        LocalTensor<DT_X> xLocal = inputQueueX_.DeQue<DT_X>();
        LocalTensor<DT_X> minLocal = inputQueueMin_.DeQue<DT_X>();
        LocalTensor<DT_X> maxLocal = inputQueueMax_.DeQue<DT_X>();
        LocalTensor<DT_X> yLocal = outputQueueY_.AllocTensor<DT_X>();

        // y = max(min(x, clip_value_max), clip_value_min)
        // 输出 Tensor 复用为中间结果（先 Min 写入 yLocal，再 Max 原地更新），无需临时 Tensor
        uint32_t count = static_cast<uint32_t>(currentNum_);
        Min(yLocal, xLocal, maxLocal, count);
        Max(yLocal, yLocal, minLocal, count);

        inputQueueX_.FreeTensor(xLocal);
        inputQueueMin_.FreeTensor(minLocal);
        inputQueueMax_.FreeTensor(maxLocal);
        outputQueueY_.EnQue(yLocal);
    }

    __aicore__ inline void CopyOut()
    {
        LocalTensor<DT_X> yLocal = outputQueueY_.DeQue<DT_X>();
        DataCopyExtParams copyParams{1, static_cast<uint32_t>(currentNum_ * sizeof(DT_X)), 0, 0, 0};
        DataCopyPad(outputGMY_[offset_], yLocal, copyParams);
        outputQueueY_.FreeTensor(yLocal);
    }

private:
    // 三条输入队列 + 一条输出队列
    TPipe pipe_;
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueueX_;
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueueMin_;
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueueMax_;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outputQueueY_;

    GlobalTensor<DT_X> inputGMX_;
    GlobalTensor<DT_X> inputGMMin_;
    GlobalTensor<DT_X> inputGMMax_;
    GlobalTensor<DT_X> outputGMY_;

    int64_t blockIdx_ = 0;
    int64_t blockNum_ = 1;
    int64_t totalLength_ = 0;
    int64_t blockStart_ = 0;
    int64_t blockLength_ = 0;
    int64_t tileNum_ = 1;
    int64_t tileLength_ = 0;
    int64_t offset_ = 0;
    int64_t currentNum_ = 0;
};

} // namespace NsClipByValue
#endif // CLIP_BY_VALUE_H