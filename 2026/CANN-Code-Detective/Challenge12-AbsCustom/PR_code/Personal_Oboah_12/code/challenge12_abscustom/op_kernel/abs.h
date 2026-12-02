/*!
 * \file abs.h
 * \brief Abs 算子 kernel 类定义
 */

#ifndef ABS_H
#define ABS_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "abs_tiling_data.h"
#include "abs_tiling_key.h"

namespace NsAbs {

using namespace AscendC;

constexpr int32_t BUFFER_NUM = 1; // 每队列 buffer 块数（双缓冲）

template <typename DT_X>
class Abs {
public:
    __aicore__ inline Abs() {}

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, const AbsTilingData* tilingData)
    {
        // 多核切分：本核负责 [blockIdx * blockFactor, blockIdx * blockFactor + 实际长度)
        const int64_t blockIdx = static_cast<int64_t>(AscendC::GetBlockIdx());
        const int64_t coreOffset = blockIdx * tilingData->blockFactor;
        if (coreOffset >= tilingData->totalNum) {
            this->coreLength = 0; // 总元素数不足以摊满所有核，本核空闲
            return;
        }
        const int64_t remainNum = tilingData->totalNum - coreOffset;
        this->coreLength = remainNum < tilingData->blockFactor ? remainNum : tilingData->blockFactor;
        this->tileLength = tilingData->ubFactor;

        // 设置本核的 Global Memory 起始地址
        this->inputGM.SetGlobalBuffer((__gm__ DT_X*)x + coreOffset, this->coreLength);
        this->outputGM.SetGlobalBuffer((__gm__ DT_X*)y + coreOffset, this->coreLength);

        // 为输入/输出队列分配 UB 内存
        this->pipe.InitBuffer(this->inputQueue, BUFFER_NUM, this->tileLength * sizeof(DT_X));
        this->pipe.InitBuffer(this->outputQueue, BUFFER_NUM, this->tileLength * sizeof(DT_X));
    }

    __aicore__ inline void Process()
    {
        // 核内分块循环：块数 = ceil(本核元素数 / 单块元素数)，尾块按剩余长度处理
        const int64_t loopCount =
            (this->coreLength + this->tileLength - 1) / this->tileLength * BUFFER_NUM;
        for (int64_t i = 0; i < loopCount; i += BUFFER_NUM) {
            const int64_t offset = i * this->tileLength / BUFFER_NUM;
            int64_t copyLength = this->coreLength - offset;
            if (copyLength > this->tileLength) {
                copyLength = this->tileLength;
            }
            CopyIn(offset, copyLength);
            Compute(copyLength);
            CopyOut(offset, copyLength);
        }
    }

private:
    __aicore__ inline void CopyIn(int64_t offset, int64_t copyLength)
    {
        LocalTensor<DT_X> xLocal = inputQueue.AllocTensor<DT_X>();
        DataCopy(xLocal, this->inputGM[offset], copyLength);
        inputQueue.EnQue(xLocal);
    }

    __aicore__ inline void Compute(int64_t copyLength)
    {
        LocalTensor<DT_X> xLocal = inputQueue.DeQue<DT_X>();
        LocalTensor<DT_X> yLocal = outputQueue.AllocTensor<DT_X>();
        AscendC::Abs(yLocal, xLocal, copyLength); // 逐元素绝对值
        outputQueue.EnQue<DT_X>(yLocal);
        inputQueue.FreeTensor(xLocal);
    }

    __aicore__ inline void CopyOut(int64_t offset, int64_t copyLength)
    {
        LocalTensor<DT_X> yLocal = outputQueue.DeQue<DT_X>();
        DataCopy(this->outputGM[offset], yLocal, copyLength);
        outputQueue.FreeTensor(yLocal);
    }

private:
    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueue;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outputQueue;

    GlobalTensor<DT_X> inputGM;
    GlobalTensor<DT_X> outputGM;

    int64_t coreLength = 0;  // 本核实际处理元素数
    int64_t tileLength = 0;  // 核内单块元素数
};

} // namespace NsAbs
#endif // ABS_H
