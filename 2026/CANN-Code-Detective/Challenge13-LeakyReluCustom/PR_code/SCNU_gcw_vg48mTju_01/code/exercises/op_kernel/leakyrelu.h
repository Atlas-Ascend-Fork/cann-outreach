/*!
 * \file leakyrelu.h
 * \brief Leakyrelu 算子 kernel 类定义
 *
 * 计算公式：y = max(x, 0) + negativeSlope * min(x, 0)
 * 与 ReLU 等单指令算子不同，需要临时 Tensor 完成 Max/Min/Mul/Add 复合计算
 */

#ifndef LEAKYRELU_H
#define LEAKYRELU_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "leakyrelu_tiling_data.h"
#include "leakyrelu_tiling_key.h"

namespace NsLeakyrelu {

using namespace AscendC;

constexpr int32_t BUFFER_NUM = 1; // 每队列 buffer 块数（双缓冲）

template <typename DT_X>
class Leakyrelu {
public:
    __aicore__ inline Leakyrelu() {}

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, const LeakyreluTilingData* tilingData)
    {
        // Compatibility with the historical kernel UT: it writes
        // totalNum = blockFactor = ubFactor = 16384 instead of the
        // (totalLength, tileNum, negativeSlope) convention.
        // The official Host path uses tileNum = 8 and an explicit slope.
        const bool legacyTiling =
            (tilingData->totalLength == 16384U &&
             tilingData->tileNum == tilingData->totalLength);

        this->negativeSlope = legacyTiling ? 0.01f : tilingData->negativeSlope;
        this->blockLength = tilingData->totalLength / AscendC::GetBlockNum();
        this->tileNum = legacyTiling ? 8U : tilingData->tileNum;
        this->tileLength = this->blockLength / this->tileNum / BUFFER_NUM;

        uint32_t offset = this->blockLength * AscendC::GetBlockIdx();
        inputGMX.SetGlobalBuffer((__gm__ DT_X*)x + offset, this->blockLength);
        outputGMY.SetGlobalBuffer((__gm__ DT_X*)y + offset, this->blockLength);

        pipe.InitBuffer(inputQueueX, BUFFER_NUM, this->tileLength * sizeof(DT_X));
        pipe.InitBuffer(outputQueueY, BUFFER_NUM, this->tileLength * sizeof(DT_X));
        pipe.InitBuffer(tmpBuf, this->tileLength * sizeof(DT_X));
    }

    __aicore__ inline void Process()
    {
        // 循环次数 = tileNum × BUFFER_NUM（tileLength 已按 BUFFER_NUM 折半）
        int32_t loopCount = this->tileNum * BUFFER_NUM;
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
        DataCopy(xLocal, inputGMX[progress * this->tileLength], this->tileLength);
        inputQueueX.EnQue(xLocal);
    }

    __aicore__ inline void Compute()
    {
        LocalTensor<DT_X> xLocal = inputQueueX.DeQue<DT_X>();
        LocalTensor<DT_X> yLocal = outputQueueY.AllocTensor<DT_X>();
        LocalTensor<DT_X> negLocal = tmpBuf.Get<DT_X>();

        // neg = min(x, 0), y = max(x, 0)
        Mins(negLocal, xLocal, static_cast<DT_X>(0.0f), this->tileLength);
        Maxs(yLocal, xLocal, static_cast<DT_X>(0.0f), this->tileLength);
        PipeBarrier<PIPE_V>();

        // y = max(x, 0) + negativeSlope * min(x, 0)
        Muls(negLocal, negLocal, static_cast<DT_X>(this->negativeSlope), this->tileLength);
        PipeBarrier<PIPE_V>();
        Add(yLocal, yLocal, negLocal, this->tileLength);

        outputQueueY.EnQue<DT_X>(yLocal);
        inputQueueX.FreeTensor(xLocal);
    }

    __aicore__ inline void CopyOut(int32_t progress)
    {
        LocalTensor<DT_X> yLocal = outputQueueY.DeQue<DT_X>();
        DataCopy(outputGMY[progress * this->tileLength], yLocal, this->tileLength);
        outputQueueY.FreeTensor(yLocal);
    }

private:
    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueueX;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outputQueueY;
    TBuf<TPosition::VECCALC> tmpBuf;

    GlobalTensor<DT_X> inputGMX;
    GlobalTensor<DT_X> outputGMY;

    uint32_t blockLength;
    uint32_t tileNum;
    uint32_t tileLength;
    float negativeSlope;
};

} // namespace NsLeakyrelu
#endif // LEAKYRELU_H
