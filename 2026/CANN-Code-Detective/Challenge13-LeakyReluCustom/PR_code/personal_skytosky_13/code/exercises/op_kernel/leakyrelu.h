/*!
 * \file leakyrelu.h
 * \brief Leakyrelu 算子 kernel 类定义
 *
 * 计算公式：y = max(x, 0) + negativeSlope * min(x, 0)
 * 与 ReLU 等单指令算子不同，需要临时 Tensor 完成 Max/Min/Mul/Add 复合计算
 *
 * 多核切分采用向上取整 + 末核钳位策略，保证任意 totalLength 下所有元素都被覆盖；
 * 单块长度受 UB 容量约束并按 32B 对齐粒度取整，尾块用 DataCopyPad 精确搬运
 */

#ifndef LEAKYRELU_H
#define LEAKYRELU_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "leakyrelu_tiling_data.h"
#include "leakyrelu_tiling_key.h"

namespace NsLeakyrelu {

using namespace AscendC;

constexpr int32_t BUFFER_NUM = 2;      // 每队列 buffer 块数（双缓冲）
constexpr uint32_t TBUF_COUNT = 6;     // UB 中 tileLength 大小的块总数：输入/输出队列各 BUFFER_NUM + 2 个 VECCALC 临时
constexpr uint32_t UB_TOTAL_BYTES = 192 * 1024;   // 910B AIV UB 容量上限（保守值，防止大张量 InitBuffer 超限）
constexpr uint32_t COPY_ALIGN_BYTES = 32;         // GM<->UB DataCopy 的 32B 对齐契约

template <typename DT_X>
class Leakyrelu {
public:
    __aicore__ inline Leakyrelu() {}

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, const LeakyreluTilingData* tilingData)
    {
        // 1. 属性 negativeSlope 经 tilingData 下发到 kernel 侧
        this->negativeSlope = tilingData->negativeSlope;
        this->tileNum = tilingData->tileNum > 0 ? tilingData->tileNum : 1;

        // 2. 多核切分（向上取整 + 对齐，保证任意 totalLength 下尾块不丢失）：
        //    blockLength = round_up(ceil(totalLength / blockNum), 对齐粒度)，
        //    末核按 totalLength 钳位，超出范围的核实际处理 0 个元素
        constexpr uint32_t alignElems = COPY_ALIGN_BYTES / static_cast<uint32_t>(sizeof(DT_X));
        uint32_t blockNum = static_cast<uint32_t>(GetBlockNum());
        this->blockLength = (static_cast<uint64_t>(tilingData->totalLength) + blockNum - 1) / blockNum;
        this->blockLength = (this->blockLength + alignElems - 1) / alignElems * alignElems;
        uint64_t startOffset = static_cast<uint64_t>(this->blockLength) * GetBlockIdx();
        this->effLength = 0;
        if (startOffset < tilingData->totalLength) {
            uint64_t remain = static_cast<uint64_t>(tilingData->totalLength) - startOffset;
            this->effLength = remain < this->blockLength ? remain : this->blockLength;
        }

        // 3. 单块元素数：结合 tileNum/BUFFER_NUM 与 UB 容量上限，按 32B 对齐粒度向下取整；
        //    本核长度小于对齐粒度时退化为单尾块模式（全部走 DataCopyPad）
        uint32_t ubCapElems = UB_TOTAL_BYTES / (TBUF_COUNT * static_cast<uint32_t>(sizeof(DT_X)));
        uint32_t tl = static_cast<uint32_t>(this->effLength) / (this->tileNum * BUFFER_NUM);
        if (tl > ubCapElems) {
            tl = ubCapElems;
        }
        tl = tl / alignElems * alignElems;
        this->tileLength = tl > 0 ? tl : static_cast<uint32_t>(this->effLength);
        if (this->tileLength == 0) {
            this->tileLength = alignElems;  // 空 tensor 防护：仍分配最小缓冲，Process 不进入循环
        }

        // 4. 设置每个核的 Global Memory 起始地址（关键的多核切分逻辑）
        inputGMX.SetGlobalBuffer((__gm__ DT_X*)x + startOffset, this->effLength);
        outputGMY.SetGlobalBuffer((__gm__ DT_X*)y + startOffset, this->effLength);

        // 5. 为队列分配 UB 内存，并为复合计算分配临时 Tensor
        pipe.InitBuffer(inputQueueX, BUFFER_NUM, this->tileLength * sizeof(DT_X));
        pipe.InitBuffer(outputQueueY, BUFFER_NUM, this->tileLength * sizeof(DT_X));
        pipe.InitBuffer(tmpBufZero, this->tileLength * sizeof(DT_X));
        pipe.InitBuffer(tmpBufAlpha, this->tileLength * sizeof(DT_X));
    }

    __aicore__ inline void Process()
    {
        if (this->effLength == 0) {
            return;  // 空 tensor 或超出 totalLength 范围的核
        }
        // 循环覆盖本核全部元素：整块走对齐 DataCopy，尾块走 DataCopyPad（只搬运有效字节）
        int32_t loopCount = static_cast<int32_t>((this->effLength + this->tileLength - 1) / this->tileLength);
        for (int32_t i = 0; i < loopCount; i++) {
            int64_t offset = static_cast<int64_t>(i) * this->tileLength;
            uint32_t curNum = static_cast<uint32_t>(this->effLength - offset);
            if (curNum > this->tileLength) {
                curNum = this->tileLength;
            }
            CopyIn(offset, curNum);
            Compute(curNum);
            CopyOut(offset, curNum);
        }
    }

private:
    // 按 32B 对齐契约选择搬运接口：整块（对齐粒度整数倍）用 DataCopy，尾块用 DataCopyPad
    __aicore__ inline bool UseAlignedCopy(uint32_t curNum) const
    {
        constexpr uint32_t alignElems = COPY_ALIGN_BYTES / static_cast<uint32_t>(sizeof(DT_X));
        return curNum == this->tileLength && this->tileLength % alignElems == 0;
    }

    __aicore__ inline void CopyIn(int64_t offset, uint32_t curNum)
    {
        LocalTensor<DT_X> xLocal = inputQueueX.template AllocTensor<DT_X>();
        if (UseAlignedCopy(curNum)) {
            DataCopy(xLocal, inputGMX[offset], curNum);
        } else {
            DataCopyExtParams extParams;
            extParams.blockCount = 1;
            extParams.blockLen = curNum * static_cast<uint32_t>(sizeof(DT_X));
            extParams.srcStride = 0;
            extParams.dstStride = 0;
            DataCopyPadExtParams<DT_X> padParams;
            padParams.isPad = false;
            padParams.rightPadding = 0;
            padParams.leftPadding = 0;
            padParams.padValue = 0;
            DataCopyPad(xLocal, inputGMX[offset], extParams, padParams);
        }
        inputQueueX.template EnQue<DT_X>(xLocal);
    }

    __aicore__ inline void Compute(uint32_t curNum)
    {
        LocalTensor<DT_X> xLocal = inputQueueX.template DeQue<DT_X>();
        LocalTensor<DT_X> yLocal = outputQueueY.template AllocTensor<DT_X>();
        // 临时 Tensor（TBuf 复用）：tZero 先当 0 广播、后复用为 α 广播；tAlpha 保存 min(x, 0)
        LocalTensor<DT_X> tZero = tmpBufZero.template Get<DT_X>();
        LocalTensor<DT_X> tAlpha = tmpBufAlpha.template Get<DT_X>();

        Duplicate<DT_X>(tZero, 0, curNum);            // tZero = 0
        Max<DT_X>(yLocal, xLocal, tZero, curNum);     // yLocal = max(x, 0)
        Min<DT_X>(tAlpha, xLocal, tZero, curNum);     // tAlpha = min(x, 0)
        Duplicate<DT_X>(tZero, static_cast<DT_X>(this->negativeSlope), curNum); // tZero = α
        Mul<DT_X>(tAlpha, tAlpha, tZero, curNum);     // tAlpha = α * min(x, 0)
        Add<DT_X>(yLocal, yLocal, tAlpha, curNum);    // yLocal = max(x, 0) + α * min(x, 0)

        outputQueueY.template EnQue<DT_X>(yLocal);
        inputQueueX.template FreeTensor(xLocal);
    }

    __aicore__ inline void CopyOut(int64_t offset, uint32_t curNum)
    {
        LocalTensor<DT_X> yLocal = outputQueueY.template DeQue<DT_X>();
        if (UseAlignedCopy(curNum)) {
            DataCopy(outputGMY[offset], yLocal, curNum);
        } else {
            // 尾块：DataCopyPad 只回写 curNum*sizeof(DT_X) 字节，不会写越界到相邻张量
            DataCopyExtParams extParams;
            extParams.blockCount = 1;
            extParams.blockLen = curNum * static_cast<uint32_t>(sizeof(DT_X));
            extParams.srcStride = 0;
            extParams.dstStride = 0;
            DataCopyPad(outputGMY[offset], yLocal, extParams);
        }
        outputQueueY.template FreeTensor(yLocal);
    }

private:
    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueueX;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outputQueueY;
    // 复合计算用的临时 Tensor（VECCALC，不参与队列同步）
    TBuf<TPosition::VECCALC> tmpBufZero;
    TBuf<TPosition::VECCALC> tmpBufAlpha;

    GlobalTensor<DT_X> inputGMX;
    GlobalTensor<DT_X> outputGMY;

    float negativeSlope;  // 属性：负半轴斜率 α
    uint64_t blockLength; // 每核切分长度（向上取整 + 对齐）
    uint64_t effLength;   // 本核实际处理的元素数（末核按 totalLength 钳位）
    uint32_t tileNum;     // 单核内分块数（tiling 下发）
    uint32_t tileLength;  // 单块元素数（受 UB 容量约束，32B 对齐）
};

} // namespace NsLeakyrelu
#endif // LEAKYRELU_H
