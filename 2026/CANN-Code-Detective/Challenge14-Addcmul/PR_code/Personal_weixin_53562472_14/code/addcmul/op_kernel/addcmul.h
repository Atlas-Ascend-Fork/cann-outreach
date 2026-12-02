/*!
 * \file addcmul.h
 * \brief Addcmul 算子 kernel 类定义
 *
 * 计算公式：y = input + value * x1 * x2
 * 三条 VECIN 队列（input/x1/x2）+ 一条 VECOUT，两块 TBuf 临时 Tensor 完成复合计算
 */

#ifndef ADDCMUL_H
#define ADDCMUL_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "addcmul_tiling_data.h"
#include "addcmul_tiling_key.h"

namespace NsAddcmul {

using namespace AscendC;

constexpr int32_t BUFFER_NUM = 2; // 每队列 buffer 块数（双缓冲）

template <typename DT_X>
class Addcmul {
public:
    __aicore__ inline Addcmul() {}

    __aicore__ inline void Init(GM_ADDR input, GM_ADDR x1, GM_ADDR x2, GM_ADDR y, const AddcmulTilingData* tilingData)
    {
        // 属性 value 经 tilingData 下发到 kernel 侧
        this->value = tilingData->value;
        // 每核处理的数据长度（多核并行）
        this->blockLength = tilingData->totalLength / AscendC::GetBlockNum();
        this->tileNum = tilingData->tileNum;
        // 单次处理的元素数（每块长度）
        this->tileLength = this->blockLength / tileNum / BUFFER_NUM;
        // 三路输入与输出均按 GetBlockIdx() 设置每核 GM 起始地址
        inputGM.SetGlobalBuffer((__gm__ DT_X*)input + this->blockLength * AscendC::GetBlockIdx(), this->blockLength);
        inputGMX1.SetGlobalBuffer((__gm__ DT_X*)x1 + this->blockLength * AscendC::GetBlockIdx(), this->blockLength);
        inputGMX2.SetGlobalBuffer((__gm__ DT_X*)x2 + this->blockLength * AscendC::GetBlockIdx(), this->blockLength);
        outputGMY.SetGlobalBuffer((__gm__ DT_X*)y + this->blockLength * AscendC::GetBlockIdx(), this->blockLength);
        // 三条 VECIN 队列 + 一条 VECOUT 队列分配 UB
        pipe.InitBuffer(inputQueue, BUFFER_NUM, this->tileLength * sizeof(DT_X));
        pipe.InitBuffer(inputQueueX1, BUFFER_NUM, this->tileLength * sizeof(DT_X));
        pipe.InitBuffer(inputQueueX2, BUFFER_NUM, this->tileLength * sizeof(DT_X));
        pipe.InitBuffer(outputQueueY, BUFFER_NUM, this->tileLength * sizeof(DT_X));
        // 临时 Tensor：mulBuf 存 x1*x2 及乘 value 结果；valBuf 存 value 广播向量
        pipe.InitBuffer(mulBuf, this->tileLength * sizeof(DT_X));
        pipe.InitBuffer(valBuf, this->tileLength * sizeof(DT_X));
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
        LocalTensor<DT_X> inputLocal = inputQueue.AllocTensor<DT_X>();
        LocalTensor<DT_X> x1Local = inputQueueX1.AllocTensor<DT_X>();
        LocalTensor<DT_X> x2Local = inputQueueX2.AllocTensor<DT_X>();
        DataCopy(inputLocal, inputGM[progress * this->tileLength], this->tileLength);
        DataCopy(x1Local, inputGMX1[progress * this->tileLength], this->tileLength);
        DataCopy(x2Local, inputGMX2[progress * this->tileLength], this->tileLength);
        inputQueue.EnQue(inputLocal);
        inputQueueX1.EnQue(x1Local);
        inputQueueX2.EnQue(x2Local);
    }

    __aicore__ inline void Compute()
    {
        LocalTensor<DT_X> inputLocal = inputQueue.DeQue<DT_X>();
        LocalTensor<DT_X> x1Local = inputQueueX1.DeQue<DT_X>();
        LocalTensor<DT_X> x2Local = inputQueueX2.DeQue<DT_X>();
        LocalTensor<DT_X> yLocal = outputQueueY.AllocTensor<DT_X>();
        LocalTensor<DT_X> mulLocal = mulBuf.Get<DT_X>();
        LocalTensor<DT_X> valLocal = valBuf.Get<DT_X>();
        // y = input + value * x1 * x2
        AscendC::Mul(mulLocal, x1Local, x2Local, this->tileLength);                  // mul = x1 * x2
        AscendC::Duplicate(valLocal, static_cast<DT_X>(this->value), this->tileLength); // val = value 广播
        AscendC::Mul(mulLocal, mulLocal, valLocal, this->tileLength);                // mul = value * x1 * x2
        AscendC::Add(yLocal, inputLocal, mulLocal, this->tileLength);                // y = input + mul
        outputQueueY.EnQue<DT_X>(yLocal);
        inputQueue.FreeTensor(inputLocal);
        inputQueueX1.FreeTensor(x1Local);
        inputQueueX2.FreeTensor(x2Local);
    }

    __aicore__ inline void CopyOut(int32_t progress)
    {
        LocalTensor<DT_X> yLocal = outputQueueY.DeQue<DT_X>();
        DataCopy(outputGMY[progress * this->tileLength], yLocal, this->tileLength);
        outputQueueY.FreeTensor(yLocal);
    }

private:
    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueue;
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueueX1;
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueueX2;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outputQueueY;
    TBuf<TPosition::VECCALC> mulBuf; // 临时：x1*x2 → value*x1*x2
    TBuf<TPosition::VECCALC> valBuf; // 临时：value 广播向量

    GlobalTensor<DT_X> inputGM;
    GlobalTensor<DT_X> inputGMX1;
    GlobalTensor<DT_X> inputGMX2;
    GlobalTensor<DT_X> outputGMY;

    float value;        // 属性：乘积缩放系数
    uint32_t blockLength; // 每核处理的元素数
    uint32_t tileNum;     // 单核内分块数
    uint32_t tileLength;  // 单核内每块元素数
};

} // namespace NsAddcmul
#endif // ADDCMUL_H
