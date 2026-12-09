
/*!
 * \file relu.h
 * \brief Relu 算子 kernel 类定义
 *
 * 计算公式：y = max(x, 0)
 */

#ifndef RELU_H
#define RELU_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "relu_tiling_data.h"
#include "relu_tiling_key.h"

namespace NsRelu {

using namespace AscendC;

constexpr int32_t BUFFER_NUM = 2;

template <typename DT_X>
class Relu {
public:
    __aicore__ inline Relu() {}

    __aicore__ inline void Init(
        GM_ADDR x,
        GM_ADDR y,
        const ReluTilingData* tilingData)
    {
        totalNum_ = tilingData->totalNum;
        blockFactor_ = tilingData->blockFactor;
        ubFactor_ = tilingData->ubFactor;

        uint32_t blockIdx = AscendC::GetBlockIdx();

        int64_t offset =
            static_cast<int64_t>(blockIdx) * blockFactor_;

        if (offset >= totalNum_) {
            blockLength_ = 0;
            return;
        }

        int64_t remain = totalNum_ - offset;

        blockLength_ =
            (blockFactor_ < remain) ? blockFactor_ : remain;

        inputGMX.SetGlobalBuffer(
            reinterpret_cast<__gm__ DT_X*>(x) + offset,
            blockLength_);

        outputGMY.SetGlobalBuffer(
            reinterpret_cast<__gm__ DT_X*>(y) + offset,
            blockLength_);

        pipe.InitBuffer(
            inputQueueX,
            BUFFER_NUM,
            ubFactor_ * sizeof(DT_X));

        pipe.InitBuffer(
            outputQueueY,
            BUFFER_NUM,
            ubFactor_ * sizeof(DT_X));
    }

    __aicore__ inline void Process()
    {
        if (blockLength_ <= 0 || ubFactor_ <= 0) {
            return;
        }

        int64_t loopCount =
            (blockLength_ + ubFactor_ - 1) / ubFactor_;

        for (int64_t i = 0; i < loopCount; ++i) {
            int64_t offset = i * ubFactor_;

            int64_t currentNum = blockLength_ - offset;

            if (currentNum > ubFactor_) {
                currentNum = ubFactor_;
            }

            CopyIn(offset, currentNum);
            Compute(currentNum);
            CopyOut(offset, currentNum);
        }
    }

private:
    __aicore__ inline void CopyIn(
        int64_t offset,
        int64_t currentNum)
    {
        LocalTensor<DT_X> inputLocal =
            inputQueueX.AllocTensor<DT_X>();

        DataCopyExtParams copyParams{
            1,
            static_cast<uint32_t>(currentNum * sizeof(DT_X)),
            0, 0, 0
        };

        DataCopyPadExtParams<DT_X> padParams{
            false, 0, 0, static_cast<DT_X>(0)
        };

        DataCopyPad(
            inputLocal,
            inputGMX[offset],
            copyParams,
            padParams);

        inputQueueX.EnQue(inputLocal);
    }

    __aicore__ inline void Compute(int64_t currentNum)
    {
        LocalTensor<DT_X> inputLocal =
            inputQueueX.DeQue<DT_X>();

        LocalTensor<DT_X> outputLocal =
            outputQueueY.AllocTensor<DT_X>();

        Maxs(
            outputLocal,
            inputLocal,
            static_cast<DT_X>(0),
            static_cast<int32_t>(currentNum));

        inputQueueX.FreeTensor(inputLocal);

        outputQueueY.EnQue(outputLocal);
    }

    __aicore__ inline void CopyOut(
        int64_t offset,
        int64_t currentNum)
    {
        LocalTensor<DT_X> outputLocal =
            outputQueueY.DeQue<DT_X>();

        DataCopyExtParams copyParams{
            1,
            static_cast<uint32_t>(currentNum * sizeof(DT_X)),
            0, 0, 0
        };

        DataCopyPad(
            outputGMY[offset],
            outputLocal,
            copyParams);

        outputQueueY.FreeTensor(outputLocal);
    }

private:
    TPipe pipe;

    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueueX;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outputQueueY;

    GlobalTensor<DT_X> inputGMX;
    GlobalTensor<DT_X> outputGMY;

    int64_t totalNum_ = 0;
    int64_t blockFactor_ = 0;
    int64_t ubFactor_ = 0;
    int64_t blockLength_ = 0;
};

} // namespace NsRelu

#endif // RELU_H
