/*!
 * \file clip_by_value.h
 * \brief ClipByValue 算子 kernel 类定义
 *
 * 计算公式：y = max(min(x, clip_value_max), clip_value_min)
 * 三输入结构（三条 VECIN 队列编排），复用 Min / Max 指令完成两次裁剪，
 * 输出 Tensor 复用为中间结果，无需属性与临时 Tensor。
 */

#ifndef CLIP_BY_VALUE_H
#define CLIP_BY_VALUE_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "clip_by_value_tiling_data.h"
#include "clip_by_value_tiling_key.h"

namespace NsClipByValue {

using namespace AscendC;

constexpr int32_t BUFFER_NUM = 1; // 每队列 buffer 块数
constexpr int64_t UB_BLOCK_BYTES = 32;

template <typename DT_X>
class ClipByValue {
public:
    __aicore__ inline ClipByValue() {}

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR clipValueMin, GM_ADDR clipValueMax, GM_ADDR y,
                                const ClipByValueTilingData* tilingData)
    {
        // 32B 对应的元素数，用于保证 GM 起始地址与每次搬运长度对齐
        constexpr int64_t alignNum = UB_BLOCK_BYTES / static_cast<int64_t>(sizeof(DT_X));

        // 1. 多核切分：每核基础长度按 32B 元素数向上对齐，保证各核 GM 起始地址对齐
        int64_t blockNum = static_cast<int64_t>(GetBlockNum());
        if (blockNum <= 0) {
            blockNum = 1;
        }
        int64_t blockIdx = static_cast<int64_t>(GetBlockIdx());
        int64_t totalLength = static_cast<int64_t>(tilingData->totalLength);
        int64_t baseLength = (totalLength + blockNum - 1) / blockNum;
        baseLength = ((baseLength + alignNum - 1) / alignNum) * alignNum;
        int64_t offset = blockIdx * baseLength;
        int64_t remain = totalLength - offset;
        if (remain < 0) {
            remain = 0;
        }
        blockLength_ = (baseLength < remain) ? baseLength : remain;

        // 2. 单核内分块长度：按 tileNum × BUFFER_NUM 均分并向上对齐
        tileNum_ = static_cast<int64_t>(tilingData->tileNum);
        if (tileNum_ <= 0) {
            tileNum_ = 1;
        }
        tileLength_ = (blockLength_ + tileNum_ * BUFFER_NUM - 1) / (tileNum_ * BUFFER_NUM);
        tileLength_ = ((tileLength_ + alignNum - 1) / alignNum) * alignNum;
        if (tileLength_ <= 0) {
            tileLength_ = alignNum;
        }

        // 3. 设置三个输入与一个输出的每核 GM 起始地址
        inputGMX.SetGlobalBuffer(reinterpret_cast<__gm__ DT_X*>(x) + offset, blockLength_);
        inputGMMin.SetGlobalBuffer(reinterpret_cast<__gm__ DT_X*>(clipValueMin) + offset, blockLength_);
        inputGMMax.SetGlobalBuffer(reinterpret_cast<__gm__ DT_X*>(clipValueMax) + offset, blockLength_);
        outputGMY.SetGlobalBuffer(reinterpret_cast<__gm__ DT_X*>(y) + offset, blockLength_);

        // 4. 为三条输入队列、一条输出队列分配 UB
        uint32_t bufferSize = static_cast<uint32_t>(tileLength_ * sizeof(DT_X));
        pipe.InitBuffer(inputQueueX, BUFFER_NUM, bufferSize);
        pipe.InitBuffer(inputQueueMin, BUFFER_NUM, bufferSize);
        pipe.InitBuffer(inputQueueMax, BUFFER_NUM, bufferSize);
        pipe.InitBuffer(outputQueueY, BUFFER_NUM, bufferSize);
    }

    __aicore__ inline void Process()
    {
        // 循环次数 = tileNum × BUFFER_NUM（tileLength 已按 BUFFER_NUM 折半）
        int32_t loopCount = static_cast<int32_t>(tileNum_ * BUFFER_NUM);
        int64_t done = 0;
        for (int32_t i = 0; i < loopCount && done < blockLength_; i++) {
            int64_t count = tileLength_;
            if (done + count > blockLength_) {
                count = blockLength_ - done;
            }
            CopyIn(i, count);
            Compute(count);
            CopyOut(i, count);
            done += count;
        }
    }

private:
    __aicore__ inline void CopyIn(int32_t progress, int64_t count)
    {
        LocalTensor<DT_X> xLocal = inputQueueX.AllocTensor<DT_X>();
        LocalTensor<DT_X> minLocal = inputQueueMin.AllocTensor<DT_X>();
        LocalTensor<DT_X> maxLocal = inputQueueMax.AllocTensor<DT_X>();
        int64_t pos = static_cast<int64_t>(progress) * tileLength_;

        if ((count * static_cast<int64_t>(sizeof(DT_X))) % UB_BLOCK_BYTES == 0) {
            DataCopy(xLocal, inputGMX[pos], static_cast<uint32_t>(count));
            DataCopy(minLocal, inputGMMin[pos], static_cast<uint32_t>(count));
            DataCopy(maxLocal, inputGMMax[pos], static_cast<uint32_t>(count));
        } else {
            // 尾块不足 32B 时改用 DataCopyPad，避免 GM 越界读
            DataCopyExtParams copyParams{1, static_cast<uint32_t>(count * sizeof(DT_X)), 0, 0, 0};
            DataCopyPadExtParams<DT_X> padParams{false, 0, 0, static_cast<DT_X>(0)};
            DataCopyPad(xLocal, inputGMX[pos], copyParams, padParams);
            DataCopyPad(minLocal, inputGMMin[pos], copyParams, padParams);
            DataCopyPad(maxLocal, inputGMMax[pos], copyParams, padParams);
        }
        inputQueueX.EnQue(xLocal);
        inputQueueMin.EnQue(minLocal);
        inputQueueMax.EnQue(maxLocal);
    }

    __aicore__ inline void Compute(int64_t count)
    {
        LocalTensor<DT_X> xLocal = inputQueueX.DeQue<DT_X>();
        LocalTensor<DT_X> minLocal = inputQueueMin.DeQue<DT_X>();
        LocalTensor<DT_X> maxLocal = inputQueueMax.DeQue<DT_X>();
        LocalTensor<DT_X> yLocal = outputQueueY.AllocTensor<DT_X>();

        int32_t calCount = static_cast<int32_t>(count);
        // y = min(x, clip_value_max)，再复用输出 Tensor 做 y = max(y, clip_value_min)
        Min(yLocal, xLocal, maxLocal, calCount);
        Max(yLocal, yLocal, minLocal, calCount);

        inputQueueX.FreeTensor(xLocal);
        inputQueueMin.FreeTensor(minLocal);
        inputQueueMax.FreeTensor(maxLocal);
        outputQueueY.EnQue(yLocal);
    }

    __aicore__ inline void CopyOut(int32_t progress, int64_t count)
    {
        LocalTensor<DT_X> yLocal = outputQueueY.DeQue<DT_X>();
        int64_t pos = static_cast<int64_t>(progress) * tileLength_;
        if ((count * static_cast<int64_t>(sizeof(DT_X))) % UB_BLOCK_BYTES == 0) {
            DataCopy(outputGMY[pos], yLocal, static_cast<uint32_t>(count));
        } else {
            // 尾块不足 32B 时只写出有效字节，避免覆盖输出张量之后的显存
            DataCopyExtParams copyParams{1, static_cast<uint32_t>(count * sizeof(DT_X)), 0, 0, 0};
            DataCopyPad(outputGMY[pos], yLocal, copyParams);
        }
        outputQueueY.FreeTensor(yLocal);
    }

private:
    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueueX;
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueueMin;
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueueMax;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outputQueueY;

    GlobalTensor<DT_X> inputGMX;
    GlobalTensor<DT_X> inputGMMin;
    GlobalTensor<DT_X> inputGMMax;
    GlobalTensor<DT_X> outputGMY;

    int64_t blockLength_ = 0;
    int64_t tileNum_ = 1;
    int64_t tileLength_ = 0;
};

} // namespace NsClipByValue
#endif // CLIP_BY_VALUE_H
