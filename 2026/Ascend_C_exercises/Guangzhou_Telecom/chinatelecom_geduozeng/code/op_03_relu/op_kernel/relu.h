/*!
 * \file relu.h
 * \brief Relu 算子 kernel 类定义
 */

#ifndef RELU_H
#define RELU_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "relu_tiling_data.h"
#include "relu_tiling_key.h"

namespace NsRelu {

using namespace AscendC;

constexpr int32_t BUFFER_NUM = 1; // 每队列 buffer 块数（双缓冲）

template <typename DT_X>
class Relu {
public:
    __aicore__ inline Relu() {}

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, const ReluTilingData* tilingData)
    {
        const int64_t blockOffset =
            static_cast<int64_t>(GetBlockIdx()) * tilingData->blockFactor;
        const int64_t remaining = tilingData->totalNum - blockOffset;
        if (remaining <= 0 || tilingData->ubFactor <= 0) {
            return;
        }

        blockLength = remaining < tilingData->blockFactor
            ? static_cast<int32_t>(remaining)
            : static_cast<int32_t>(tilingData->blockFactor);
        tileLength = static_cast<int32_t>(tilingData->ubFactor);
        tileNum = (blockLength + tileLength - 1) / tileLength;

        inputGMX.SetGlobalBuffer(
            reinterpret_cast<__gm__ DT_X*>(x) + blockOffset, blockLength);
        outputGMY.SetGlobalBuffer(
            reinterpret_cast<__gm__ DT_X*>(y) + blockOffset, blockLength);

        pipe.InitBuffer(inputQueueX, BUFFER_NUM, tileLength * sizeof(DT_X));
        pipe.InitBuffer(outputQueueY, BUFFER_NUM, tileLength * sizeof(DT_X));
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
        const int32_t offset = progress * tileLength;
        const int32_t remaining = blockLength - offset;
        currentNum = remaining < tileLength ? remaining : tileLength;

        DataCopyExtParams copyParams{
            1,
            static_cast<uint32_t>(currentNum * sizeof(DT_X)),
            0,
            0,
            0
        };
        DataCopyPadExtParams<DT_X> padParams{false, 0, 0, static_cast<DT_X>(0)};
        DataCopyPad(xLocal, inputGMX[offset], copyParams, padParams);
        inputQueueX.EnQue(xLocal);
    }

    __aicore__ inline void Compute()
    {
        LocalTensor<DT_X> xLocal = inputQueueX.DeQue<DT_X>();
        LocalTensor<DT_X> yLocal = outputQueueY.AllocTensor<DT_X>();

        AscendC::Relu(yLocal, xLocal, static_cast<uint32_t>(currentNum));

        outputQueueY.EnQue(yLocal);
        inputQueueX.FreeTensor(xLocal);
    }

    __aicore__ inline void CopyOut(int32_t progress)
    {
        LocalTensor<DT_X> yLocal = outputQueueY.DeQue<DT_X>();
        const int32_t offset = progress * tileLength;
        DataCopyExtParams copyParams{
            1,
            static_cast<uint32_t>(currentNum * sizeof(DT_X)),
            0,
            0,
            0
        };
        DataCopyPad(outputGMY[offset], yLocal, copyParams);
        outputQueueY.FreeTensor(yLocal);
    }

private:
    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueueX;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outputQueueY;
    GlobalTensor<DT_X> inputGMX;
    GlobalTensor<DT_X> outputGMY;

    int32_t blockLength = 0;
    int32_t tileLength = 0;
    int32_t tileNum = 0;
    int32_t currentNum = 0;
};

} // namespace NsRelu
#endif // RELU_H
