/*!
 * \file addcmul.h
 * \brief Addcmul 算子 kernel 类定义
 *
 * 计算公式：y = input + value * x1 * x2
 * 系列首个三输入算子：三条 VECIN 队列编排，三路 Global Memory 按核切分，
 * kernel 内通过 Mul/Mul/Add + Duplicate 复合计算实现，需要临时 Tensor
 *
 * 多核切分采用向上取整 + 末核钳位策略，保证任意 totalLength 下所有元素都被覆盖；
 * 单块长度受 UB 容量约束并按 32B 对齐粒度取整，尾块用 DataCopyPad 精确搬运
 */

#ifndef ADDCMUL_H
#define ADDCMUL_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "addcmul_tiling_data.h"
#include "addcmul_tiling_key.h"

namespace NsAddcmul {

using namespace AscendC;

constexpr int32_t BUFFER_NUM = 2;      // 每队列 buffer 块数（双缓冲）
constexpr uint32_t TBUF_COUNT = 10;    // UB 中 tileLength 大小的块总数：三条输入队列 + 输出队列各 BUFFER_NUM + 2 个 VECCALC 临时
constexpr uint32_t UB_TOTAL_BYTES = 192 * 1024;   // 910B AIV UB 容量上限（保守值，防止大张量 InitBuffer 超限）
constexpr uint32_t COPY_ALIGN_BYTES = 32;         // GM<->UB DataCopy 的 32B 对齐契约

template <typename DT_X>
class Addcmul {
public:
    __aicore__ inline Addcmul() {}

    __aicore__ inline void Init(GM_ADDR input, GM_ADDR x1, GM_ADDR x2, GM_ADDR y,
        const AddcmulTilingData* tilingData)
    {
        // 1. 属性 value 经 tilingData 下发到 kernel 侧
        this->value = tilingData->value;
        this->tileNum = tilingData->tileNum > 0 ? tilingData->tileNum : 1;

        // 2. 多核切分（向上取整 + 对齐，保证任意 totalLength 下尾块不丢失）：
        //    blockLength = round_up(ceil(totalLength / blockNum), 对齐粒度)，
        //    末核按 totalLength 钳位，超出范围的核实际处理 0 个元素
        constexpr uint32_t alignElems = COPY_ALIGN_BYTES / static_cast<uint32_t>(sizeof(DT_X));
        uint32_t blockNum = static_cast<uint32_t>(GetBlockNum());
        this->blockLength = (tilingData->totalLength + blockNum - 1) / blockNum;
        this->blockLength = (this->blockLength + alignElems - 1) / alignElems * alignElems;
        uint64_t startOffset = this->blockLength * GetBlockIdx();
        this->effLength = 0;
        if (startOffset < tilingData->totalLength) {
            uint64_t remain = tilingData->totalLength - startOffset;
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

        // 4. 设置每个核的 Global Memory 起始地址（关键的多核切分逻辑，三输入一输出同切分）
        inputGM.SetGlobalBuffer((__gm__ DT_X*)input + startOffset, this->effLength);
        inputGMX1.SetGlobalBuffer((__gm__ DT_X*)x1 + startOffset, this->effLength);
        inputGMX2.SetGlobalBuffer((__gm__ DT_X*)x2 + startOffset, this->effLength);
        outputGMY.SetGlobalBuffer((__gm__ DT_X*)y + startOffset, this->effLength);

        // 5. 为三条输入队列与输出队列分配 UB 内存，并为复合计算分配临时 Tensor
        pipe.InitBuffer(inputQueueIn, BUFFER_NUM, this->tileLength * sizeof(DT_X));
        pipe.InitBuffer(inputQueueX1, BUFFER_NUM, this->tileLength * sizeof(DT_X));
        pipe.InitBuffer(inputQueueX2, BUFFER_NUM, this->tileLength * sizeof(DT_X));
        pipe.InitBuffer(outputQueueY, BUFFER_NUM, this->tileLength * sizeof(DT_X));
        pipe.InitBuffer(tmpBufMul, this->tileLength * sizeof(DT_X));
        pipe.InitBuffer(tmpBufValue, this->tileLength * sizeof(DT_X));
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
        LocalTensor<DT_X> inputLocal = inputQueueIn.template AllocTensor<DT_X>();
        LocalTensor<DT_X> x1Local = inputQueueX1.template AllocTensor<DT_X>();
        LocalTensor<DT_X> x2Local = inputQueueX2.template AllocTensor<DT_X>();
        if (UseAlignedCopy(curNum)) {
            DataCopy(inputLocal, inputGM[offset], curNum);
            DataCopy(x1Local, inputGMX1[offset], curNum);
            DataCopy(x2Local, inputGMX2[offset], curNum);
        } else {
            // 尾块：DataCopyPad 只搬运 curNum*sizeof(DT_X) 字节，不越界访问相邻张量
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
            DataCopyPad(inputLocal, inputGM[offset], extParams, padParams);
            DataCopyPad(x1Local, inputGMX1[offset], extParams, padParams);
            DataCopyPad(x2Local, inputGMX2[offset], extParams, padParams);
        }
        inputQueueIn.template EnQue<DT_X>(inputLocal);
        inputQueueX1.template EnQue<DT_X>(x1Local);
        inputQueueX2.template EnQue<DT_X>(x2Local);
    }

    __aicore__ inline void Compute(uint32_t curNum)
    {
        LocalTensor<DT_X> inputLocal = inputQueueIn.template DeQue<DT_X>();
        LocalTensor<DT_X> x1Local = inputQueueX1.template DeQue<DT_X>();
        LocalTensor<DT_X> x2Local = inputQueueX2.template DeQue<DT_X>();
        LocalTensor<DT_X> yLocal = outputQueueY.template AllocTensor<DT_X>();
        // 临时 Tensor（TBuf 复用）：tMul 存 x1*x2 中间结果，tValue 存 value 广播
        LocalTensor<DT_X> tMul = tmpBufMul.template Get<DT_X>();
        LocalTensor<DT_X> tValue = tmpBufValue.template Get<DT_X>();

        Mul<DT_X>(tMul, x1Local, x2Local, curNum);            // tMul = x1 * x2
        Duplicate<DT_X>(tValue, static_cast<DT_X>(this->value), curNum); // tValue = value
        Mul<DT_X>(tMul, tMul, tValue, curNum);                // tMul = value * x1 * x2
        Add<DT_X>(yLocal, inputLocal, tMul, curNum);          // yLocal = input + value * x1 * x2

        outputQueueY.template EnQue<DT_X>(yLocal);
        inputQueueIn.template FreeTensor(inputLocal);
        inputQueueX1.template FreeTensor(x1Local);
        inputQueueX2.template FreeTensor(x2Local);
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
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueueIn;
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueueX1;
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueueX2;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outputQueueY;
    // 复合计算用的临时 Tensor（VECCALC，不参与队列同步）
    TBuf<TPosition::VECCALC> tmpBufMul;
    TBuf<TPosition::VECCALC> tmpBufValue;

    GlobalTensor<DT_X> inputGM;
    GlobalTensor<DT_X> inputGMX1;
    GlobalTensor<DT_X> inputGMX2;
    GlobalTensor<DT_X> outputGMY;

    float value;          // 属性：乘积缩放系数
    uint64_t blockLength; // 每核切分长度（向上取整 + 对齐）
    uint64_t effLength;   // 本核实际处理的元素数（末核按 totalLength 钳位）
    uint32_t tileNum;     // 单核内分块数（tiling 下发）
    uint32_t tileLength;  // 单块元素数（受 UB 容量约束，32B 对齐）
};

} // namespace NsAddcmul
#endif // ADDCMUL_H
