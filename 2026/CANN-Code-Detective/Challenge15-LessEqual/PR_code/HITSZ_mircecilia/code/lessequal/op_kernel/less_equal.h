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
#include "less_equal_tiling_key.h"

namespace NsLessEqual {

using namespace AscendC;

constexpr int32_t BUFFER_NUM = 2; // 每队列 buffer 块数（双缓冲）

template <typename DT_X>
class LessEqual {
public:
    __aicore__ inline LessEqual() {}

    __aicore__ inline void Init(GM_ADDR x1, GM_ADDR x2, GM_ADDR y, const LessEqualTilingData* tilingData)
    {
        // 1. 计算每核处理的数据长度（多核并行）与单次流水块长度
        this->blockLength = tilingData->totalLength / AscendC::GetBlockNum();
        this->tileNum = tilingData->tileNum;
        this->tileLength = this->blockLength / this->tileNum / BUFFER_NUM;

        // 2. 设置两个输入与一个输出的每核 Global Memory 起始地址（输出为 bool/uint8，1 字节/元素）
        inputGMX1.SetGlobalBuffer((__gm__ DT_X*)x1 + this->blockLength * AscendC::GetBlockIdx(), this->blockLength);
        inputGMX2.SetGlobalBuffer((__gm__ DT_X*)x2 + this->blockLength * AscendC::GetBlockIdx(), this->blockLength);
        outputGMY.SetGlobalBuffer((__gm__ uint8_t*)y + this->blockLength * AscendC::GetBlockIdx(), this->blockLength);

        // 3. 为两条输入队列分配 UB 内存（按输入 dtype）
        pipe.InitBuffer(inputQueueX1, BUFFER_NUM, this->tileLength * sizeof(DT_X));
        pipe.InitBuffer(inputQueueX2, BUFFER_NUM, this->tileLength * sizeof(DT_X));

        // 4. 输出队列按 uint8（1 字节/元素）分配，并为掩码/真值/假值分配三块临时 TBuf
        pipe.InitBuffer(outputQueueY, BUFFER_NUM, this->tileLength * sizeof(uint8_t));

        uint32_t maskBufSize = ((this->tileLength / 8 + 255) / 256) * 256;
        pipe.InitBuffer(maskBuf, maskBufSize);
        pipe.InitBuffer(trueBuf, this->tileLength * sizeof(DT_X));
        pipe.InitBuffer(falseBuf, this->tileLength * sizeof(DT_X));

        // 预初始化常驻真值（1）与假值（0）向量，避免在每次 Compute 迭代中重复 Duplicate
        LocalTensor<DT_X> trueLocal = trueBuf.Get<DT_X>();
        LocalTensor<DT_X> falseLocal = falseBuf.Get<DT_X>();
        AscendC::Duplicate(trueLocal, static_cast<DT_X>(1.0f), this->tileLength);
        AscendC::Duplicate(falseLocal, static_cast<DT_X>(0.0f), this->tileLength);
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
        LocalTensor<DT_X> x1Local = inputQueueX1.AllocTensor<DT_X>();
        LocalTensor<DT_X> x2Local = inputQueueX2.AllocTensor<DT_X>();
        DataCopy(x1Local, inputGMX1[progress * this->tileLength], this->tileLength);
        DataCopy(x2Local, inputGMX2[progress * this->tileLength], this->tileLength);
        inputQueueX1.EnQue(x1Local);
        inputQueueX2.EnQue(x2Local);
    }

    __aicore__ inline void CastToBool(LocalTensor<uint8_t>& yLocal, LocalTensor<float>& selLocal,
                                      LocalTensor<float>& tmpBufLocal)
    {
        // Ascend 910B 不支持 float 直接 Cast 到 uint8_t，需经 half 中转（复用已消费完的 x2Local）
        LocalTensor<half> halfLocal = tmpBufLocal.ReinterpretCast<half>();
        AscendC::Cast(halfLocal, selLocal, RoundMode::CAST_NONE, this->tileLength);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(yLocal, halfLocal, RoundMode::CAST_RINT, this->tileLength);
    }

    __aicore__ inline void CastToBool(LocalTensor<uint8_t>& yLocal, LocalTensor<half>& selLocal,
                                      LocalTensor<half>& tmpBufLocal)
    {
        (void)tmpBufLocal;
        AscendC::Cast(yLocal, selLocal, RoundMode::CAST_RINT, this->tileLength);
    }

    __aicore__ inline void Compute()
    {
        LocalTensor<DT_X> x1Local = inputQueueX1.DeQue<DT_X>();
        LocalTensor<DT_X> x2Local = inputQueueX2.DeQue<DT_X>();
        LocalTensor<uint8_t> yLocal = outputQueueY.AllocTensor<uint8_t>();

        LocalTensor<uint8_t> maskLocal = maskBuf.Get<uint8_t>();
        LocalTensor<DT_X> trueLocal = trueBuf.Get<DT_X>();
        LocalTensor<DT_X> falseLocal = falseBuf.Get<DT_X>();

        // 1. 逐元素比较：生成位掩码 maskLocal（x1 <= x2 对应 bit 为 1）
        AscendC::Compare(maskLocal, x1Local, x2Local, CMPMODE::LE, this->tileLength);
        AscendC::PipeBarrier<PIPE_V>();

        // 2. 按掩码选择：真选 1，假选 0（结果写回已消费的 x1Local，与 trueLocal/falseLocal 内存无混叠）
        constexpr uint32_t elemsPerRepeat = 256 / sizeof(DT_X);
        uint32_t totalRepeats = this->tileLength / elemsPerRepeat;
        BinaryRepeatParams repeatParams = {1, 1, 1, 8, 8, 8};
        uint32_t offset = 0;
        while (totalRepeats > 0) {
            // 每次最多 224 次 repeat，确保 maskLocal[offset / 8] 始终满足 256 字节对齐
            uint8_t curRepeats = static_cast<uint8_t>(totalRepeats > 224 ? 224 : totalRepeats);
            AscendC::Select(x1Local[offset], maskLocal[offset / 8], trueLocal[offset], falseLocal[offset],
                            SELMODE::VSEL_TENSOR_TENSOR_MODE, static_cast<uint64_t>(elemsPerRepeat), curRepeats,
                            repeatParams);
            offset += static_cast<uint32_t>(curRepeats) * elemsPerRepeat;
            totalRepeats -= curRepeats;
        }
        AscendC::PipeBarrier<PIPE_V>();

        // 3. 将 DT_X 选择结果 (1.0 / 0.0) 转换为 bool/uint8_t (1 / 0)
        CastToBool(yLocal, x1Local, x2Local);

        outputQueueY.EnQue<uint8_t>(yLocal);
        inputQueueX1.FreeTensor(x1Local);
        inputQueueX2.FreeTensor(x2Local);
    }

    __aicore__ inline void CopyOut(int32_t progress)
    {
        LocalTensor<uint8_t> yLocal = outputQueueY.DeQue<uint8_t>();
        DataCopy(outputGMY[progress * this->tileLength], yLocal, this->tileLength);
        outputQueueY.FreeTensor(yLocal);
    }

private:
    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueueX1;
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueueX2;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outputQueueY;

    TBuf<TPosition::VECCALC> maskBuf;
    TBuf<TPosition::VECCALC> trueBuf;
    TBuf<TPosition::VECCALC> falseBuf;

    GlobalTensor<DT_X> inputGMX1;
    GlobalTensor<DT_X> inputGMX2;
    GlobalTensor<uint8_t> outputGMY;

    uint32_t blockLength; // 每核处理的元素数
    uint32_t tileNum;     // 单核内分块数
    uint32_t tileLength;  // 单核内每块元素数
};

} // namespace NsLessEqual
#endif // LESS_EQUAL_H
