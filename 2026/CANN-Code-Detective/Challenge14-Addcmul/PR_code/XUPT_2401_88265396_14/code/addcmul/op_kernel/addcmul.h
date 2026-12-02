/*!
 * \file addcmul.h
 * \brief Addcmul 算子 kernel 类定义
 *
 * 计算公式：y = input + value * x1 * x2
 * 系列首个三输入算子：三条 VECIN 队列的流水编排 + 两块临时 Tensor 完成 Mul/Mul/Add 复合计算
 */

#ifndef ADDCMUL_H
#define ADDCMUL_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "addcmul_tiling_data.h"
#include "addcmul_tiling_key.h"

namespace NsAddcmul {

using namespace AscendC;

constexpr uint32_t BUFFER_NUM = 2;
constexpr uint32_t MAX_TILE_LENGTH = 1024;

template <typename DT_X>
class Addcmul {
public:
    __aicore__ inline Addcmul() {}

    __aicore__ inline void Init(GM_ADDR input, GM_ADDR x1, GM_ADDR x2, GM_ADDR y, const AddcmulTilingData* tilingData)
    {
        const uint32_t totalLength = tilingData->totalLength;
        const uint32_t blockCount = GetBlockNum();
        const uint32_t blockIdx = GetBlockIdx();
        // 按 32 字节单元分核，只有最后一核可能包含未对齐的尾部。
        const uint32_t totalUnits = 1 + (totalLength - 1) / ALIGN_ELEMENTS;
        const uint32_t unitsPerBlock = totalUnits / blockCount;
        const uint32_t extraUnits = totalUnits % blockCount;
        const uint32_t firstUnit = blockIdx * unitsPerBlock + Min(blockIdx, extraUnits);
        const uint32_t blockOffset = firstUnit * ALIGN_ELEMENTS;
        const uint32_t blockUnits = unitsPerBlock + (blockIdx < extraUnits ? 1 : 0);
        blockLength = Min(blockUnits * ALIGN_ELEMENTS, totalLength - blockOffset);
        value = tilingData->value;
        const uint32_t tileCount = tilingData->tileNum * BUFFER_NUM;
        const uint32_t tileUnits = 1 + (blockUnits - 1) / tileCount;
        tileLength = Min(tileUnits * ALIGN_ELEMENTS, MAX_TILE_LENGTH);

        inputGm.SetGlobalBuffer(reinterpret_cast<__gm__ DT_X*>(input) + blockOffset, blockLength);
        x1Gm.SetGlobalBuffer(reinterpret_cast<__gm__ DT_X*>(x1) + blockOffset, blockLength);
        x2Gm.SetGlobalBuffer(reinterpret_cast<__gm__ DT_X*>(x2) + blockOffset, blockLength);
        yGm.SetGlobalBuffer(reinterpret_cast<__gm__ DT_X*>(y) + blockOffset, blockLength);

        const uint32_t tileBytes = tileLength * sizeof(DT_X);
        pipe.InitBuffer(inputQueue, BUFFER_NUM, tileBytes);
        pipe.InitBuffer(x1Queue, BUFFER_NUM, tileBytes);
        pipe.InitBuffer(x2Queue, BUFFER_NUM, tileBytes);
        pipe.InitBuffer(outputQueue, BUFFER_NUM, tileBytes);
        pipe.InitBuffer(productBuffer, tileLength * sizeof(float));
        pipe.InitBuffer(scratchBuffer, tileLength * sizeof(float));
    }

    __aicore__ inline void Process()
    {
        for (uint32_t offset = 0; offset < blockLength; offset += tileLength) {
            const uint32_t count = Min(tileLength, blockLength - offset);
            CopyIn(offset, count);
            Compute(count);
            CopyOut(offset, count);
        }
    }

private:
    static constexpr uint32_t ALIGN_ELEMENTS = ADDCMUL_COPY_ALIGN_BYTES / sizeof(DT_X);

    __aicore__ static inline uint32_t Min(uint32_t a, uint32_t b)
    {
        return a < b ? a : b;
    }

    __aicore__ inline void CopyIn(uint32_t offset, uint32_t count)
    {
        auto inputLocal = inputQueue.AllocTensor<DT_X>();
        auto x1Local = x1Queue.AllocTensor<DT_X>();
        auto x2Local = x2Queue.AllocTensor<DT_X>();
        if (count % ALIGN_ELEMENTS == 0) {
            DataCopy(inputLocal, inputGm[offset], count);
            DataCopy(x1Local, x1Gm[offset], count);
            DataCopy(x2Local, x2Gm[offset], count);
        } else {
            const DataCopyExtParams copyParams{1, count * static_cast<uint32_t>(sizeof(DT_X)), 0, 0, 0};
            const DataCopyPadExtParams<DT_X> padParams{};
            DataCopyPad(inputLocal, inputGm[offset], copyParams, padParams);
            DataCopyPad(x1Local, x1Gm[offset], copyParams, padParams);
            DataCopyPad(x2Local, x2Gm[offset], copyParams, padParams);
        }
        inputQueue.EnQue(inputLocal);
        x1Queue.EnQue(x1Local);
        x2Queue.EnQue(x2Local);
    }

    __aicore__ inline void Compute(uint32_t count)
    {
        auto inputLocal = inputQueue.DeQue<DT_X>();
        auto x1Local = x1Queue.DeQue<DT_X>();
        auto x2Local = x2Queue.DeQue<DT_X>();
        auto yLocal = outputQueue.AllocTensor<DT_X>();
        auto product = productBuffer.Get<float>();
        auto scratch = scratchBuffer.Get<float>();

        if constexpr (sizeof(DT_X) == sizeof(float)) {
            Mul(product, x1Local, x2Local, count);
            Duplicate(scratch, value, count);
            PipeBarrier<PIPE_V>();
            Mul(product, product, scratch, count);
            PipeBarrier<PIPE_V>();
            AscendC::Add(yLocal, inputLocal, product, count);
        } else {
            // FP16 输入在 FP32 中计算，写回时统一舍入。
            Cast(product, x1Local, RoundMode::CAST_NONE, count);
            Cast(scratch, x2Local, RoundMode::CAST_NONE, count);
            PipeBarrier<PIPE_V>();
            Mul(product, product, scratch, count);
            PipeBarrier<PIPE_V>();
            Duplicate(scratch, value, count);
            PipeBarrier<PIPE_V>();
            Mul(product, product, scratch, count);
            PipeBarrier<PIPE_V>();
            Cast(scratch, inputLocal, RoundMode::CAST_NONE, count);
            PipeBarrier<PIPE_V>();
            AscendC::Add(product, scratch, product, count);
            PipeBarrier<PIPE_V>();
            Cast(yLocal, product, RoundMode::CAST_RINT, count);
        }

        // 两个临时缓冲区将在下一块的向量计算中复用。
        PipeBarrier<PIPE_V>();
        outputQueue.EnQue(yLocal);
        inputQueue.FreeTensor(inputLocal);
        x1Queue.FreeTensor(x1Local);
        x2Queue.FreeTensor(x2Local);
    }

    __aicore__ inline void CopyOut(uint32_t offset, uint32_t count)
    {
        auto yLocal = outputQueue.DeQue<DT_X>();
        if (count % ALIGN_ELEMENTS == 0) {
            DataCopy(yGm[offset], yLocal, count);
        } else {
            const DataCopyExtParams copyParams{1, count * static_cast<uint32_t>(sizeof(DT_X)), 0, 0, 0};
            DataCopyPad(yGm[offset], yLocal, copyParams);
        }
        outputQueue.FreeTensor(yLocal);
    }

private:
    TPipe pipe;
    TQue<QuePosition::VECIN, 1> inputQueue;
    TQue<QuePosition::VECIN, 1> x1Queue;
    TQue<QuePosition::VECIN, 1> x2Queue;
    TQue<QuePosition::VECOUT, 1> outputQueue;
    TBuf<QuePosition::VECCALC> productBuffer;
    TBuf<QuePosition::VECCALC> scratchBuffer;

    GlobalTensor<DT_X> inputGm;
    GlobalTensor<DT_X> x1Gm;
    GlobalTensor<DT_X> x2Gm;
    GlobalTensor<DT_X> yGm;
    uint32_t blockLength;
    uint32_t tileLength;
    float value;
};

} // namespace NsAddcmul
#endif // ADDCMUL_H
