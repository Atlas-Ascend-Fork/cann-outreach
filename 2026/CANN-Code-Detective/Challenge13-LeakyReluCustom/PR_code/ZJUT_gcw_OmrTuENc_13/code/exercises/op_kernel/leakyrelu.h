/*!
 * \file leakyrelu.h
 * \brief Leakyrelu 算子 kernel 类定义
 *
 * 计算公式：y = max(x, 0) + negativeSlope * min(x, 0)
 * 与 ReLU 等单指令算子不同，需要临时 Tensor 完成 Max/Min/Mul/Add 复合计算
 *
 * 切分约定（与 tiling 侧一致）：
 *   1. 每核处理 blockFactor 个元素，最后一个核处理 lastBlockLength 个元素，
 *      Σ coreLength == totalNum，不用整除结果直接决定长度，尾部元素不会丢失；
 *   2. blockFactor / ubFactor 由 tiling 保证为 32B 对齐，
 *      因此除最后一块外 DataCopy 的搬运字节数恒为 32B 整数倍；
 *   3. 最后一块长度可能非对齐，统一走 DataCopyPad，避免被静默截断。
 */

#ifndef LEAKYRELU_H
#define LEAKYRELU_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "leakyrelu_tiling_data.h"
#include "leakyrelu_tiling_key.h"

namespace NsLeakyrelu {

using namespace AscendC;

constexpr int32_t BUFFER_NUM = 1;       // 每队列 buffer 块数
constexpr int64_t UB_BLOCK_BYTES = 32;  // UB / GM 搬运的 32B 对齐粒度

template <typename DT_X>
class Leakyrelu {
public:
    __aicore__ inline Leakyrelu() {}

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, const LeakyreluTilingData* tilingData)
    {
        // 1. 属性 negativeSlope 经 tilingData 下发到 kernel 侧
        this->negativeSlope = tilingData->negativeSlope;
        // 2. 32B 对齐所需的元素个数：fp32 -> 8，fp16 -> 16
        this->alignElems = UB_BLOCK_BYTES / static_cast<int64_t>(sizeof(DT_X));
        if (this->alignElems < 1) {
            this->alignElems = 1;
        }
        // 3. 每核处理长度由 tiling 下发，不做整除截断；异常值兜底，避免空块
        int64_t totalNum = tilingData->totalNum;
        int64_t blockFactor = tilingData->blockFactor;
        if (blockFactor <= 0) {
            blockFactor = totalNum;
        }
        this->blockFactor = blockFactor;

        int64_t blockIdx = static_cast<int64_t>(AscendC::GetBlockIdx());
        int64_t blockNum = static_cast<int64_t>(AscendC::GetBlockNum());
        int64_t offset = blockFactor * blockIdx;
        // 4. 最后一个核处理余量，保证各核元素数之和等于 totalNum
        int64_t coreLength = blockFactor;
        if (blockIdx == blockNum - 1 && tilingData->lastBlockLength > 0) {
            coreLength = tilingData->lastBlockLength;
        }
        if (coreLength > totalNum - offset) {
            coreLength = totalNum - offset;
        }
        // 5. 单次 UB 处理元素数
        int64_t tileLength = tilingData->ubFactor;
        if (tileLength <= 0) {
            tileLength = blockFactor;
        }
        if (tileLength > coreLength) {
            tileLength = coreLength;
        }
        // 6. 空核 / 空块早退保护，避免 InitBuffer(0) 与 0 长度搬运
        if (coreLength <= 0 || tileLength <= 0) {
            this->valid = false;
            return;
        }
        this->coreLength = coreLength;
        this->tileLength = tileLength;
        this->valid = true;
        // 7. 设置每个核的 Global Memory 起始地址（关键的多核切分逻辑），偏移量为 blockFactor 整数倍（32B 对齐）
        inputGMX.SetGlobalBuffer((__gm__ DT_X*)x + offset, coreLength);
        outputGMY.SetGlobalBuffer((__gm__ DT_X*)y + offset, coreLength);
        // 8. 为队列分配 UB 内存，并为复合计算分配临时 Tensor
        pipe.InitBuffer(inputQueueX, BUFFER_NUM, this->tileLength * sizeof(DT_X));
        pipe.InitBuffer(outputQueueY, BUFFER_NUM, this->tileLength * sizeof(DT_X));
        pipe.InitBuffer(tmpZeroBuf, this->tileLength * sizeof(DT_X));
        pipe.InitBuffer(tmpBuf, this->tileLength * sizeof(DT_X));
    }

    __aicore__ inline void Process()
    {
        if (!this->valid) {
            return;
        }
        // 循环次数按本核实际长度计算，最后一块取余量
        int64_t loopCount = (this->coreLength + this->tileLength - 1) / this->tileLength;
        for (int64_t i = 0; i < loopCount; i++) {
            int64_t currentNum = this->tileLength;
            if (i == loopCount - 1) {
                currentNum = this->coreLength - i * this->tileLength;
            }
            CopyIn(i, currentNum);
            Compute(currentNum);
            CopyOut(i, currentNum);
        }
    }

private:
    __aicore__ inline void CopyIn(int64_t progress, int64_t currentNum)
    {
        LocalTensor<DT_X> xLocal = inputQueueX.AllocTensor<DT_X>();
        int64_t offset = progress * this->tileLength;
        if (currentNum % this->alignElems == 0) {
            // 32B 对齐，普通搬运
            DataCopy(xLocal, inputGMX[offset], currentNum);
        } else {
            // 尾块非对齐，用 DataCopyPad 按实际长度搬运，避免静默截断
            DataCopyExtParams copyParams{1, static_cast<uint32_t>(currentNum * sizeof(DT_X)), 0, 0, 0};
            DataCopyPadExtParams<DT_X> padParams;
            DataCopyPad(xLocal, inputGMX[offset], copyParams, padParams);
        }
        inputQueueX.EnQue(xLocal);
    }

    __aicore__ inline void Compute(int64_t currentNum)
    {
        // y = max(x, 0) + α * min(x, 0)
        LocalTensor<DT_X> xLocal = inputQueueX.DeQue<DT_X>();
        LocalTensor<DT_X> yLocal = outputQueueY.AllocTensor<DT_X>();
        LocalTensor<DT_X> zeroLocal = tmpZeroBuf.Get<DT_X>();
        LocalTensor<DT_X> tmpLocal = tmpBuf.Get<DT_X>();

        const DT_X zero = static_cast<DT_X>(0);
        const DT_X slope = static_cast<DT_X>(this->negativeSlope);

        Duplicate(zeroLocal, zero, currentNum);              // 0 向量
        Max(yLocal, xLocal, zeroLocal, currentNum);          // max(x, 0)
        Min(tmpLocal, xLocal, zeroLocal, currentNum);        // min(x, 0)
        Muls(tmpLocal, tmpLocal, slope, currentNum);         // α * min(x, 0)
        Add(yLocal, yLocal, tmpLocal, currentNum);           // max + α * min

        outputQueueY.EnQue<DT_X>(yLocal);
        inputQueueX.FreeTensor(xLocal);
    }

    __aicore__ inline void CopyOut(int64_t progress, int64_t currentNum)
    {
        LocalTensor<DT_X> yLocal = outputQueueY.DeQue<DT_X>();
        int64_t offset = progress * this->tileLength;
        if (currentNum % this->alignElems == 0) {
            DataCopy(outputGMY[offset], yLocal, currentNum);
        } else {
            DataCopyExtParams copyParams{1, static_cast<uint32_t>(currentNum * sizeof(DT_X)), 0, 0, 0};
            DataCopyPad(outputGMY[offset], yLocal, copyParams);
        }
        outputQueueY.FreeTensor(yLocal);
    }

private:
    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueueX;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outputQueueY;
    TBuf<TPosition::VECCALC> tmpZeroBuf;  // 复合计算临时 Tensor：0 向量
    TBuf<TPosition::VECCALC> tmpBuf;      // 复合计算临时 Tensor：min / 中间结果

    GlobalTensor<DT_X> inputGMX;
    GlobalTensor<DT_X> outputGMY;

    float negativeSlope = 0.01f;  // 属性：负半轴斜率 α
    int64_t blockFactor = 0;      // 每核处理的元素数（32B 对齐）
    int64_t tileLength = 0;       // 单次 UB 处理的元素数（32B 对齐）
    int64_t coreLength = 0;       // 当前核实际处理的元素数
    int64_t alignElems = 8;       // 32B 对应的元素个数
    bool valid = false;           // 当前核是否有数据要处理
};

} // namespace NsLeakyrelu
#endif // LEAKYRELU_H
