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

constexpr int32_t BUFFER_NUM = 1; // 每队列 buffer 块数（双缓冲）

template <typename DT_X>
class LessEqual {
public:
    __aicore__ inline LessEqual() {}

    __aicore__ inline void Init(GM_ADDR x1, GM_ADDR x2, GM_ADDR y, const LessEqualTilingData* tilingData)
    {
        // 每核处理的数据长度（多核并行）
        this->blockLength = tilingData->totalLength / AscendC::GetBlockNum();
        this->tileNum = tilingData->tileNum;
        this->tileLength = this->blockLength / this->tileNum / BUFFER_NUM;

        // UB 容量保护：单块最多 8192 个元素（float 输入时约 124KB，低于 192KB 上限）
        constexpr uint32_t MAX_TILE_LENGTH = 8192;
        if (this->tileLength > MAX_TILE_LENGTH) {
            this->tileLength = MAX_TILE_LENGTH;
            this->tileNum = (this->blockLength + this->tileLength - 1) / this->tileLength;
        }
        if (this->tileLength == 0) {
            this->tileLength = 1;
            this->tileNum = this->blockLength;
        }

        // 输出为 bool/uint8，每元素 1 字节，与输入 dtype 不同
        inputGMX1.SetGlobalBuffer((__gm__ DT_X*)x1 + this->blockLength * AscendC::GetBlockIdx(), this->blockLength);
        inputGMX2.SetGlobalBuffer((__gm__ DT_X*)x2 + this->blockLength * AscendC::GetBlockIdx(), this->blockLength);
        outputGMY.SetGlobalBuffer((__gm__ uint8_t*)y + this->blockLength * AscendC::GetBlockIdx(), this->blockLength);

        // 两条输入队列按输入 dtype 分配，输出队列按 uint8 分配
        pipe.InitBuffer(inputQueueX1, BUFFER_NUM, this->tileLength * sizeof(DT_X));
        pipe.InitBuffer(inputQueueX2, BUFFER_NUM, this->tileLength * sizeof(DT_X));
        pipe.InitBuffer(outputQueueY, BUFFER_NUM, this->tileLength * sizeof(uint8_t));

        // Compare 产生 bit mask（每元素 1 bit），Select 仅支持 half/float，故真/假值与选择结果用 half
        uint32_t maskBytes = (this->tileLength + 7) / 8;
        pipe.InitBuffer(maskBuf, (maskBytes + 31) / 32 * 32);
        uint32_t halfBytes = (this->tileLength * sizeof(half) + 31) / 32 * 32;
        pipe.InitBuffer(trueBuf, halfBytes);
        pipe.InitBuffer(falseBuf, halfBytes);
        pipe.InitBuffer(selectBuf, halfBytes);
    }

    __aicore__ inline void Process()
    {
        // 真值/假值在整个 kernel 生命周期内不变，只初始化一次，避免每次循环重复 Duplicate
        AscendC::Duplicate(trueBuf.Get<half>(), static_cast<half>(1.0f), this->tileLength);
        AscendC::Duplicate(falseBuf.Get<half>(), static_cast<half>(0.0f), this->tileLength);
        AscendC::PipeBarrier<PIPE_V>();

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

    __aicore__ inline void Compute()
    {
        LocalTensor<DT_X> x1Local = inputQueueX1.DeQue<DT_X>();
        LocalTensor<DT_X> x2Local = inputQueueX2.DeQue<DT_X>();
        LocalTensor<uint8_t> yLocal = outputQueueY.AllocTensor<uint8_t>();

        LocalTensor<uint8_t> maskLocal = maskBuf.Get<uint8_t>();
        LocalTensor<half> trueLocal = trueBuf.Get<half>();
        LocalTensor<half> falseLocal = falseBuf.Get<half>();
        LocalTensor<half> selectLocal = selectBuf.Get<half>();

        AscendC::Compare(maskLocal, x1Local, x2Local, CMPMODE::LE, this->tileLength);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Select(selectLocal, maskLocal, trueLocal, falseLocal,
            SELMODE::VSEL_TENSOR_TENSOR_MODE, this->tileLength);
        AscendC::PipeBarrier<PIPE_V>();
        // Select 输出为 half 的 1.0/0.0，转成 bool 所需的 uint8 的 1/0
        AscendC::Cast(yLocal, selectLocal, RoundMode::CAST_NONE, this->tileLength);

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
    TQue<TPosition::VECIN, BUFFER_NUM> inputQueueX1;
    TQue<TPosition::VECIN, BUFFER_NUM> inputQueueX2;
    TQue<TPosition::VECOUT, BUFFER_NUM> outputQueueY;

    TBuf<TPosition::VECCALC> maskBuf;
    TBuf<TPosition::VECCALC> trueBuf;
    TBuf<TPosition::VECCALC> falseBuf;
    TBuf<TPosition::VECCALC> selectBuf;

    GlobalTensor<DT_X> inputGMX1;
    GlobalTensor<DT_X> inputGMX2;
    GlobalTensor<uint8_t> outputGMY;

    uint32_t blockLength; // 每核处理的元素数
    uint32_t tileNum;     // 单核内分块数
    uint32_t tileLength;  // 单核内每块元素数
};

} // namespace NsLessEqual
#endif // LESS_EQUAL_H
