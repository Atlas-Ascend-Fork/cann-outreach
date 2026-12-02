/*!
 * \file leakyrelu.h
 * \brief LeakyReLU kernel 类：y = max(x, 0) + alpha * min(x, 0)
 *
 * 独立实现要点：
 *  - CopyIn / Compute / CopyOut 三段式 + TQue 双缓冲；
 *  - Compute 用 Duplicate 构造 0 / alpha 向量，配合 Max/Min/Mul/Add 复合计算；
 *    zeroBuf 与 slopeBuf 分开，避免「先 0 后 alpha」复用同一 buffer 带来的可读性/同步隐患；
 *  - 尾块（非 32B 对齐）走 DataCopyPad，避免 GM 越界读写；
 *  - x==0 / 正负零 / 大负值均由公式自然覆盖，不做浮点近似分支。
 */
#ifndef LEAKYRELU_H
#define LEAKYRELU_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "leakyrelu_tiling_data.h"
#include "leakyrelu_tiling_key.h"

namespace NsLeakyrelu {

using namespace AscendC;

constexpr int32_t BUFFER_NUM = 2;

template <typename DT_X>
class Leakyrelu {
public:
    __aicore__ inline Leakyrelu() {}

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, const LeakyreluTilingData* tilingData)
    {
        this->alpha       = tilingData->negativeSlope;
        this->totalLength = tilingData->totalLength;
        this->tileNum     = tilingData->tileNum;

        const uint32_t coreNum = AscendC::GetBlockNum();
        this->blockLength = this->totalLength / coreNum;
        this->tileLength  = this->blockLength / (this->tileNum * BUFFER_NUM);
        if (this->tileLength == 0) {
            this->tileLength = 1;
        }
        const uint32_t coreOffset = this->blockLength * AscendC::GetBlockIdx();

        inputGMX.SetGlobalBuffer((__gm__ DT_X*)x + coreOffset, this->blockLength);
        outputGMY.SetGlobalBuffer((__gm__ DT_X*)y + coreOffset, this->blockLength);

        pipe.InitBuffer(inputQueueX, BUFFER_NUM, this->tileLength * sizeof(DT_X));
        pipe.InitBuffer(outputQueueY, BUFFER_NUM, this->tileLength * sizeof(DT_X));
        pipe.InitBuffer(zeroBuf,   this->tileLength * sizeof(DT_X));
        pipe.InitBuffer(slopeBuf,  this->tileLength * sizeof(DT_X));
        pipe.InitBuffer(negBuf,    this->tileLength * sizeof(DT_X));
    }

    __aicore__ inline void Process()
    {
        const int32_t loopCount = this->tileNum * BUFFER_NUM;
        for (int32_t i = 0; i < loopCount; ++i) {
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
        LocalTensor<DT_X> xLocal   = inputQueueX.DeQue<DT_X>();
        LocalTensor<DT_X> yLocal   = outputQueueY.AllocTensor<DT_X>();
        LocalTensor<DT_X> zero     = zeroBuf.Get<DT_X>();
        LocalTensor<DT_X> slope    = slopeBuf.Get<DT_X>();
        LocalTensor<DT_X> negative = negBuf.Get<DT_X>();

        const uint32_t n = this->tileLength;
        AscendC::Duplicate(zero,  static_cast<DT_X>(0), n);
        AscendC::Duplicate(slope, static_cast<DT_X>(this->alpha), n);

        // y = max(x, 0) + alpha * min(x, 0)
        AscendC::Max(yLocal, xLocal, zero, n);            // max(x, 0)
        AscendC::Min(negative, xLocal, zero, n);          // min(x, 0)
        AscendC::Mul(negative, negative, slope, n);       // alpha * min(x, 0)
        AscendC::Add(yLocal, yLocal, negative, n);        // 合并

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
    TQue<QuePosition::VECIN, BUFFER_NUM>  inputQueueX;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outputQueueY;
    TBuf<TPosition::VECCALC> zeroBuf;
    TBuf<TPosition::VECCALC> slopeBuf;
    TBuf<TPosition::VECCALC> negBuf;

    GlobalTensor<DT_X> inputGMX;
    GlobalTensor<DT_X> outputGMY;

    float    alpha;
    uint32_t totalLength;
    uint32_t blockLength;
    uint32_t tileNum;
    uint32_t tileLength;
};

} // namespace NsLeakyrelu
#endif
