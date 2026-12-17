/*!
 * \file less_equal.h
 * \brief LessEqual 算子 kernel 类定义
 *
 * 计算公式：y = (x1 <= x2)，输出为 bool（1 字节/元素）
 * 系列首个输出类型与输入不同的算子：Compare + Select 数据通路，输出队列按 uint8 分配
 *
 * 关键约束：
 *   1. 输出 1 字节/元素，32B 对应 32 个元素，因此 tileLength 取 32 的倍数，
 *      两路输入（fp32 需 8 元素对齐、fp16 需 16 元素对齐）与输出的 DataCopy 同时满足 32B 对齐；
 *   2. Compare 的 dst 是位掩码（1 bit/元素），buffer 按 tileLength/8 字节再向上 32B 对齐；
 *   3. Duplicate 不支持 uint8（仅 half / bf16 / int16 / uint16 / int32 / uint32 / float），
 *      因此真值 / 假值用 half 构造，Select 在 half 上完成，最后 Cast 到 uint8 输出。
 */

#ifndef LESS_EQUAL_H
#define LESS_EQUAL_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "less_equal_tiling_data.h"
#include "less_equal_tiling_key.h"

namespace NsLessEqual {

using namespace AscendC;

constexpr int32_t BUFFER_NUM = 2;       // 每队列 buffer 块数（双缓冲）
constexpr int64_t UB_BLOCK_BYTES = 32;  // UB / GM 搬运的 32B 对齐粒度

template <typename DT_X>
class LessEqual {
public:
    __aicore__ inline LessEqual() {}

    __aicore__ inline void Init(GM_ADDR x1, GM_ADDR x2, GM_ADDR y, const LessEqualTilingData* tilingData)
    {
        // 1. 每核处理的数据长度（多核并行），最后一核取余量
        int64_t totalLength = static_cast<int64_t>(tilingData->totalLength);
        int64_t blockIdx = static_cast<int64_t>(AscendC::GetBlockIdx());
        int64_t blockNum = static_cast<int64_t>(AscendC::GetBlockNum());
        int64_t tileNum = static_cast<int64_t>(tilingData->tileNum);
        if (tileNum <= 0) {
            tileNum = 1;
        }
        this->blockLength = (blockNum > 0) ? (totalLength / blockNum) : totalLength;

        int64_t coreLength = this->blockLength;
        if (blockIdx == blockNum - 1) {
            coreLength = totalLength - this->blockLength * blockIdx;
        }
        if (coreLength > this->blockLength) {
            coreLength = this->blockLength;
        }
        if (coreLength <= 0) {
            this->coreLength = 0;
            this->tileLength = 0;
            return;
        }
        this->coreLength = coreLength;

        // 2. 单轮 UB 处理元素数：按 tileNum 折分后向下对齐到 32 的倍数
        //    （输出 1 字节/元素，32B = 32 元素，这是本题对齐的瓶颈）
        int64_t tileLength = (this->blockLength / tileNum) / UB_BLOCK_BYTES * UB_BLOCK_BYTES;
        if (tileLength <= 0) {
            tileLength = coreLength;
        }
        this->tileLength = tileLength;
        // 队列实际分配的元素数：向上取到 32 的倍数，保证 Compare 的 calCount 不越界
        this->ubElems = (tileLength + UB_BLOCK_BYTES - 1) / UB_BLOCK_BYTES * UB_BLOCK_BYTES;

        // 3. mask 的字节数：1 bit/元素，再向上 32B 对齐
        this->maskBytes = (this->ubElems / 8 + UB_BLOCK_BYTES - 1) / UB_BLOCK_BYTES * UB_BLOCK_BYTES;

        // 4. 32B 对齐所需的输入元素个数：fp32 -> 8，fp16 -> 16
        this->alignIn = UB_BLOCK_BYTES / static_cast<int64_t>(sizeof(DT_X));
        if (this->alignIn < 1) {
            this->alignIn = 1;
        }

        // 5. 两路输入与一路输出共用同一个偏移切分（输出为 uint8，元素偏移 == 字节偏移）
        int64_t gmOffset = this->blockLength * blockIdx;
        inputGMX1.SetGlobalBuffer((__gm__ DT_X*)x1 + gmOffset, coreLength);
        inputGMX2.SetGlobalBuffer((__gm__ DT_X*)x2 + gmOffset, coreLength);
        outputGMY.SetGlobalBuffer((__gm__ uint8_t*)y + gmOffset, coreLength);

        // 6. 两条输入队列按输入 dtype 分配，输出队列按 uint8 分配
        pipe.InitBuffer(inputQueueX1, BUFFER_NUM, this->ubElems * sizeof(DT_X));
        pipe.InitBuffer(inputQueueX2, BUFFER_NUM, this->ubElems * sizeof(DT_X));
        pipe.InitBuffer(outputQueueY, BUFFER_NUM, this->ubElems * sizeof(uint8_t));
        // 7. 比较 / 选择用的临时 Tensor：位掩码（uint8）+ 真值 / 假值 / 中间结果（half）
        pipe.InitBuffer(maskBuf, this->maskBytes);
        pipe.InitBuffer(trueBuf, this->ubElems * sizeof(half));
        pipe.InitBuffer(falseBuf, this->ubElems * sizeof(half));
        pipe.InitBuffer(tmpBuf, this->ubElems * sizeof(half));
    }

    __aicore__ inline void Process()
    {
        if (this->coreLength <= 0 || this->tileLength <= 0) {
            return;
        }
        // 循环次数按本核实际长度上取整，最后一块取余量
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
        LocalTensor<DT_X> x1Local = inputQueueX1.AllocTensor<DT_X>();
        LocalTensor<DT_X> x2Local = inputQueueX2.AllocTensor<DT_X>();
        int64_t offset = progress * this->tileLength;
        if (currentNum % this->alignIn == 0) {
            // 32B 对齐，普通搬运
            DataCopy(x1Local, inputGMX1[offset], currentNum);
            DataCopy(x2Local, inputGMX2[offset], currentNum);
        } else {
            // 尾块非对齐，用 DataCopyPad 按实际长度搬运，避免被静默截断
            DataCopyExtParams copyParams{1, static_cast<uint32_t>(currentNum * sizeof(DT_X)), 0, 0, 0};
            DataCopyPadExtParams<DT_X> padParams;
            DataCopyPad(x1Local, inputGMX1[offset], copyParams, padParams);
            DataCopyPad(x2Local, inputGMX2[offset], copyParams, padParams);
        }
        inputQueueX1.EnQue(x1Local);
        inputQueueX2.EnQue(x2Local);
    }

    __aicore__ inline void Compute(int64_t currentNum)
    {
        LocalTensor<DT_X> x1Local = inputQueueX1.DeQue<DT_X>();
        LocalTensor<DT_X> x2Local = inputQueueX2.DeQue<DT_X>();
        LocalTensor<uint8_t> yLocal = outputQueueY.AllocTensor<uint8_t>();
        LocalTensor<uint8_t> maskLocal = maskBuf.Get<uint8_t>();
        LocalTensor<half> trueLocal = trueBuf.Get<half>();
        LocalTensor<half> falseLocal = falseBuf.Get<half>();
        LocalTensor<half> tmpLocal = tmpBuf.Get<half>();

        // 预生成真值 1 / 假值 0（half；Duplicate 不支持 uint8）
        Duplicate(trueLocal, static_cast<half>(1.0f), static_cast<uint32_t>(this->ubElems));
        Duplicate(falseLocal, static_cast<half>(0.0f), static_cast<uint32_t>(this->ubElems));

        // 1. 逐元素比较 x1 <= x2，结果写入位掩码（1 bit/元素）
        //    Compare 只写 ceil(currentNum/8) 字节，掩码尾部位不会被 Select 使用，无需预先清零
        Compare(maskLocal, x1Local, x2Local, CMPMODE::LE, static_cast<uint32_t>(currentNum));
        // 2. 按掩码在 half 上选择：真 -> 1.0，假 -> 0.0
        Select(tmpLocal, maskLocal, trueLocal, falseLocal, SELMODE::VSEL_TENSOR_TENSOR_MODE,
               static_cast<uint32_t>(currentNum));
        // 3. 转成 bool（1 字节/元素）：1.0 -> 1，0.0 -> 0
        Cast(yLocal, tmpLocal, RoundMode::CAST_NONE, static_cast<uint32_t>(currentNum));

        outputQueueY.EnQue<uint8_t>(yLocal);
        inputQueueX1.FreeTensor(x1Local);
        inputQueueX2.FreeTensor(x2Local);
    }

    __aicore__ inline void CopyOut(int64_t progress, int64_t currentNum)
    {
        LocalTensor<uint8_t> yLocal = outputQueueY.DeQue<uint8_t>();
        int64_t offset = progress * this->tileLength;
        if (currentNum % UB_BLOCK_BYTES == 0) {
            // 输出 1 字节/元素，32B 对齐即 currentNum 为 32 的倍数
            DataCopy(outputGMY[offset], yLocal, static_cast<uint32_t>(currentNum));
        } else {
            DataCopyExtParams copyParams{1, static_cast<uint32_t>(currentNum), 0, 0, 0};
            DataCopyPad(outputGMY[offset], yLocal, copyParams);
        }
        outputQueueY.FreeTensor(yLocal);
    }

private:
    TPipe pipe;
    // 两条输入队列 + 一条 uint8 输出队列，深度均为 BUFFER_NUM，形成 CopyIn/Compute/CopyOut 流水
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueueX1;
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueueX2;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outputQueueY;
    // 比较 / 选择用的临时 Tensor
    TBuf<TPosition::VECCALC> maskBuf;   // 位掩码：1 bit/元素（uint8）
    TBuf<TPosition::VECCALC> trueBuf;   // 真值 1.0（half）
    TBuf<TPosition::VECCALC> falseBuf;  // 假值 0.0（half）
    TBuf<TPosition::VECCALC> tmpBuf;    // Select 的 half 中间结果

    GlobalTensor<DT_X> inputGMX1;
    GlobalTensor<DT_X> inputGMX2;
    GlobalTensor<uint8_t> outputGMY;

    int64_t blockLength = 0;   // 每核处理的元素数（多核切分步长）
    int64_t coreLength = 0;    // 当前核实际处理的元素数（最后一核取余量）
    int64_t tileLength = 0;    // 单轮 UB 处理的元素数（32 的倍数）
    int64_t ubElems = 0;       // 队列实际分配的元素数
    int64_t maskBytes = 0;     // 位掩码字节数（32B 对齐）
    int64_t alignIn = 8;       // 输入 32B 对应的元素个数
};

} // namespace NsLessEqual
#endif // LESS_EQUAL_H
