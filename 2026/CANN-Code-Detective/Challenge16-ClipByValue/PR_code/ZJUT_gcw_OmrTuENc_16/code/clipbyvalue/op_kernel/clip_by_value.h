/*!
 * \file clip_by_value.h
 * \brief ClipByValue 算子 kernel 类定义
 *
 * 计算公式：y = max(min(x, clip_value_max), clip_value_min)
 * 三输入结构（同挑战 14 的三队列编排），复用 Max/Min 指令完成两次裁剪，无需临时 Tensor
 *
 * 切分约定（与 tiling 侧一致）：
 *   1. 每核处理 blockLength 个元素，最后一个核取余量，各核元素数之和 == totalLength；
 *   2. 单次 UB 处理 tileLength = blockLength / tileNum / BUFFER_NUM 个元素，
 *      循环 tileNum × BUFFER_NUM 次正好覆盖整核长度；
 *   3. 四路 Global Memory 共用同一个偏移 blockLength * blockIdx，
 *      三个输入与一个输出必须完全对齐，否则整体错位（编译不报错，只有 WA 会暴露）；
 *   4. Min 的结果直接落在输出 Tensor 上，再原地做 Max，省掉一个临时 Tensor。
 */

#ifndef CLIP_BY_VALUE_H
#define CLIP_BY_VALUE_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "clip_by_value_tiling_data.h"
#include "clip_by_value_tiling_key.h"

namespace NsClipByValue {

using namespace AscendC;

constexpr int32_t BUFFER_NUM = 1; // 每队列 buffer 块数（双缓冲）

template <typename DT_X>
class ClipByValue {
public:
    __aicore__ inline ClipByValue() {}

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR clipValueMin, GM_ADDR clipValueMax, GM_ADDR y,
                                const ClipByValueTilingData* tilingData)
    {
        // 1. 计算每核处理的数据长度（多核并行），最后一个核取余量，保证 Σ 各核 == totalLength
        int64_t totalLength = static_cast<int64_t>(tilingData->totalLength);
        int64_t blockNum = static_cast<int64_t>(AscendC::GetBlockNum());
        if (blockNum < 1) {
            blockNum = 1;
        }
        int64_t blockIdx = static_cast<int64_t>(AscendC::GetBlockIdx());
        int64_t blockLength = totalLength / blockNum;
        int64_t coreLength = blockLength;
        if (blockIdx == blockNum - 1) {
            coreLength = totalLength - blockLength * (blockNum - 1);
        }

        // 2. 单核内分块数：若每块不足 1 个元素，逐次折半，避免 InitBuffer(0) 与 0 长度搬运
        int64_t tileNum = static_cast<int64_t>(tilingData->tileNum);
        if (tileNum < 1) {
            tileNum = 1;
        }
        while (tileNum > 1 && (coreLength / tileNum / BUFFER_NUM) <= 0) {
            tileNum >>= 1;
        }
        int64_t tileLength = coreLength / tileNum / BUFFER_NUM;
        if (tileLength <= 0) {
            this->valid = false;
            return;
        }
        this->valid = true;
        this->tileNum = static_cast<uint32_t>(tileNum);
        this->tileLength = static_cast<uint32_t>(tileLength);

        // 3. 设置三个输入与一个输出的每核 Global Memory 起始地址（关键的多核切分逻辑）
        //    四路共用同一个偏移，必须完全一致
        int64_t offset = blockLength * blockIdx;
        inputGMX.SetGlobalBuffer((__gm__ DT_X*)x + offset, coreLength);
        inputGMMin.SetGlobalBuffer((__gm__ DT_X*)clipValueMin + offset, coreLength);
        inputGMMax.SetGlobalBuffer((__gm__ DT_X*)clipValueMax + offset, coreLength);
        outputGMY.SetGlobalBuffer((__gm__ DT_X*)y + offset, coreLength);

        // 4. 为三条输入队列、一条输出队列分配 UB 内存
        pipe.InitBuffer(inputQueueX, BUFFER_NUM, this->tileLength * sizeof(DT_X));
        pipe.InitBuffer(inputQueueMin, BUFFER_NUM, this->tileLength * sizeof(DT_X));
        pipe.InitBuffer(inputQueueMax, BUFFER_NUM, this->tileLength * sizeof(DT_X));
        pipe.InitBuffer(outputQueueY, BUFFER_NUM, this->tileLength * sizeof(DT_X));
    }

    __aicore__ inline void Process()
    {
        if (!this->valid) {
            return;
        }
        // 循环次数 = tileNum × BUFFER_NUM（tileLength 已按 BUFFER_NUM 折半）
        int32_t loopCount = static_cast<int32_t>(this->tileNum) * BUFFER_NUM;
        for (int32_t i = 0; i < loopCount; i++) {
            CopyIn(i);
            Compute();
            CopyOut(i);
        }
    }

private:
    __aicore__ inline void CopyIn(int32_t progress)
    {
        LocalTensor<DT_X> xLocal = inputQueueX.AllocTensor<DT_X>();
        LocalTensor<DT_X> minLocal = inputQueueMin.AllocTensor<DT_X>();
        LocalTensor<DT_X> maxLocal = inputQueueMax.AllocTensor<DT_X>();
        DataCopy(xLocal, inputGMX[progress * this->tileLength], this->tileLength);
        DataCopy(minLocal, inputGMMin[progress * this->tileLength], this->tileLength);
        DataCopy(maxLocal, inputGMMax[progress * this->tileLength], this->tileLength);
        inputQueueX.EnQue(xLocal);
        inputQueueMin.EnQue(minLocal);
        inputQueueMax.EnQue(maxLocal);
    }

    __aicore__ inline void Compute()
    {
        // y = max(min(x, clip_value_max), clip_value_min)
        // 先 Min 再 Max，顺序不能反；Min 的结果直接落在输出 Tensor 上做中间结果
        LocalTensor<DT_X> xLocal = inputQueueX.DeQue<DT_X>();
        LocalTensor<DT_X> minLocal = inputQueueMin.DeQue<DT_X>();
        LocalTensor<DT_X> maxLocal = inputQueueMax.DeQue<DT_X>();
        LocalTensor<DT_X> yLocal = outputQueueY.AllocTensor<DT_X>();

        AscendC::Min(yLocal, xLocal, maxLocal, this->tileLength); // y = min(x, clip_value_max)
        AscendC::Max(yLocal, yLocal, minLocal, this->tileLength); // y = max(y, clip_value_min)

        outputQueueY.EnQue<DT_X>(yLocal);
        inputQueueX.FreeTensor(xLocal);
        inputQueueMin.FreeTensor(minLocal);
        inputQueueMax.FreeTensor(maxLocal);
    }

    __aicore__ inline void CopyOut(int32_t progress)
    {
        LocalTensor<DT_X> yLocal = outputQueueY.DeQue<DT_X>();
        DataCopy(outputGMY[progress * this->tileLength], yLocal, this->tileLength);
        outputQueueY.FreeTensor(yLocal);
    }

private:
    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueueX;    // 输入 x
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueueMin;  // 输入 clip_value_min
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueueMax;  // 输入 clip_value_max
    TQue<QuePosition::VECOUT, BUFFER_NUM> outputQueueY;  // 输出 y

    GlobalTensor<DT_X> inputGMX;
    GlobalTensor<DT_X> inputGMMin;
    GlobalTensor<DT_X> inputGMMax;
    GlobalTensor<DT_X> outputGMY;

    uint32_t tileNum = 1;    // 单核内分块数
    uint32_t tileLength = 0; // 单核内每块元素数
    bool valid = false;      // 当前核是否有数据要处理
};

} // namespace NsClipByValue
#endif // CLIP_BY_VALUE_H
