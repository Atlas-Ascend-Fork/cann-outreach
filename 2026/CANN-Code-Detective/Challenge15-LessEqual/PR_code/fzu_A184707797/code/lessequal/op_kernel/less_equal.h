/*!
 * \file less_equal.h
 * \brief LessEqual 算子 kernel 类定义
 *
 * 计算公式：y = (x1 <= x2)，输出为 bool（1 字节/元素）
 * 系列首个输出类型与输入不同的算子：Compare + Select 数据通路，输出队列按 uint8 分配
 */

#ifndef LESS_EQUAL_H
#define LESS_EQUAL_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "less_equal_tiling_data.h"

namespace NsLessEqual {

using namespace AscendC;

template <typename DT_X, int32_t BUFFER_NUM = LessEqualPolicy::kBufferNum,
          bool USE_SCALAR_SELECT = LessEqualPolicy::kScalarSelect>
class LessEqual {
public:
    __aicore__ inline LessEqual() {}

    __aicore__ inline void Init(GM_ADDR x1, GM_ADDR x2, GM_ADDR y, const LessEqualTilingData* tilingData)
    {
        blockLength = tilingData->totalLength / GetBlockNum();
        tileNum = tilingData->tileNum;
        tileLength = blockLength / tileNum;
        const uint32_t offset = GetBlockIdx() * blockLength;
        x1Gm.SetGlobalBuffer((__gm__ DT_X*)x1 + offset, blockLength);
        x2Gm.SetGlobalBuffer((__gm__ DT_X*)x2 + offset, blockLength);
        yGm.SetGlobalBuffer((__gm__ uint8_t*)y + offset, blockLength);
        pipe.InitBuffer(x1Queue, BUFFER_NUM, tileLength * sizeof(DT_X));
        pipe.InitBuffer(x2Queue, BUFFER_NUM, tileLength * sizeof(DT_X));
        pipe.InitBuffer(yQueue, BUFFER_NUM, tileLength * sizeof(uint8_t));
        pipe.InitBuffer(maskBuf, ((tileLength + 255) / 256) * 32);
        if constexpr (sizeof(DT_X) == sizeof(float)) {
            pipe.InitBuffer(selectedBuf, tileLength * sizeof(half));
            if constexpr (USE_SCALAR_SELECT) {
                Duplicate(selectedBuf.Get<half>(), static_cast<half>(1), tileLength);
            } else {
                pipe.InitBuffer(trueBuf, tileLength * sizeof(half));
                pipe.InitBuffer(falseBuf, tileLength * sizeof(half));
                Duplicate(trueBuf.Get<half>(), static_cast<half>(1), tileLength);
                Duplicate(falseBuf.Get<half>(), static_cast<half>(0), tileLength);
            }
        } else {
            pipe.InitBuffer(selectedBuf, tileLength * sizeof(DT_X));
            if constexpr (USE_SCALAR_SELECT) {
                Duplicate(selectedBuf.Get<DT_X>(), static_cast<DT_X>(1), tileLength);
            } else {
                pipe.InitBuffer(trueBuf, tileLength * sizeof(DT_X));
                pipe.InitBuffer(falseBuf, tileLength * sizeof(DT_X));
                Duplicate(trueBuf.Get<DT_X>(), static_cast<DT_X>(1), tileLength);
                Duplicate(falseBuf.Get<DT_X>(), static_cast<DT_X>(0), tileLength);
            }
        }
        PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void Process()
    {
        // tileNum is the actual loop count; queue depth does not alter tile length.
        int32_t loopCount = this->tileNum;
        for (int32_t i = 0; i < loopCount; i++) {
            CopyIn(i);
            Compute();
            CopyOut(i);
        }
    }

private:
    __aicore__ inline void CopyIn(int32_t progress)
    {
        LocalTensor<DT_X> a = x1Queue.template AllocTensor<DT_X>();
        LocalTensor<DT_X> b = x2Queue.template AllocTensor<DT_X>();
        DataCopy(a, x1Gm[progress * tileLength], tileLength);
        DataCopy(b, x2Gm[progress * tileLength], tileLength);
        x1Queue.EnQue(a);
        x2Queue.EnQue(b);
    }

    __aicore__ inline void Compute()
    {
        LocalTensor<DT_X> a = x1Queue.template DeQue<DT_X>();
        LocalTensor<DT_X> b = x2Queue.template DeQue<DT_X>();
        LocalTensor<uint8_t> out = yQueue.template AllocTensor<uint8_t>();
        LocalTensor<uint8_t> mask = maskBuf.Get<uint8_t>();
        Compare(mask, a, b, CMPMODE::LE, tileLength);
        PipeBarrier<PIPE_V>();
        if constexpr (sizeof(DT_X) == sizeof(float)) {
            LocalTensor<half> selected = selectedBuf.Get<half>();
            if constexpr (USE_SCALAR_SELECT) {
                Select(selected, mask, selected, static_cast<half>(0),
                       SELMODE::VSEL_TENSOR_SCALAR_MODE, tileLength);
            } else {
                Select(selected, mask, trueBuf.Get<half>(), falseBuf.Get<half>(),
                       SELMODE::VSEL_TENSOR_TENSOR_MODE, tileLength);
            }
            PipeBarrier<PIPE_V>();
            Cast(out, selected, RoundMode::CAST_NONE, tileLength);
        } else {
            LocalTensor<DT_X> selected = selectedBuf.Get<DT_X>();
            if constexpr (USE_SCALAR_SELECT) {
                Select(selected, mask, selected, static_cast<DT_X>(0),
                       SELMODE::VSEL_TENSOR_SCALAR_MODE, tileLength);
            } else {
                Select(selected, mask, trueBuf.Get<DT_X>(), falseBuf.Get<DT_X>(),
                       SELMODE::VSEL_TENSOR_TENSOR_MODE, tileLength);
            }
            PipeBarrier<PIPE_V>();
            Cast(out, selected, RoundMode::CAST_NONE, tileLength);
        }
        yQueue.EnQue(out);
        x1Queue.FreeTensor(a);
        x2Queue.FreeTensor(b);
    }

    __aicore__ inline void CopyOut(int32_t progress)
    {
        LocalTensor<uint8_t> out = yQueue.template DeQue<uint8_t>();
        DataCopy(yGm[progress * tileLength], out, tileLength);
        yQueue.FreeTensor(out);
    }

private:
    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> x1Queue, x2Queue;
    TQue<QuePosition::VECOUT, BUFFER_NUM> yQueue;
    TBuf<QuePosition::VECCALC> maskBuf, trueBuf, falseBuf, selectedBuf;
    GlobalTensor<DT_X> x1Gm, x2Gm;
    GlobalTensor<uint8_t> yGm;
    uint32_t blockLength, tileNum, tileLength;
};

} // namespace NsLessEqual
#endif // LESS_EQUAL_H
