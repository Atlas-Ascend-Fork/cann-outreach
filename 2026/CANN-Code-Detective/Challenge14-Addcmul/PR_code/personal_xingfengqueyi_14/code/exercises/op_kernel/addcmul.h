/*!
 * \file addcmul.h
 * \brief Addcmul 算子 kernel 类定义
 *
 * 三输入组合计算算子：y = input + value * x1 * x2
 * 三条 TQue<VECIN> 队列（input / x1 / x2）+ 一条 TQue<VECOUT> 队列（y），
 * 两块 TBuf<VECCALC> 临时 Tensor（x1*x2 乘积、value 广播），
 * kernel 内通过 Mul / Duplicate / Mul / Add 复合计算实现。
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
        // 多核数据切分：blockFactor = ceil(totalLength / GetBlockNum())，
        // 末核按剩余元素数收敛，保证任意 totalLength 下各核数据不重不漏
        const uint64_t total = static_cast<uint64_t>(tilingData->totalLength);
        const uint64_t blockNum = static_cast<uint64_t>(AscendC::GetBlockNum());
        const uint64_t blockFactor = blockNum > 0 ? (total + blockNum - 1) / blockNum : 0;
        const uint64_t start = static_cast<uint64_t>(AscendC::GetBlockIdx()) * blockFactor;
        this->blockLength = static_cast<uint32_t>(
            start + blockFactor <= total ? blockFactor : (total > start ? total - start : 0));
        this->tileNum = tilingData->tileNum;
        // 单次处理的元素数（每块长度，按 BUFFER_NUM 折半以形成双缓冲流水）
        this->tileLength = this->blockLength / this->tileNum / BUFFER_NUM;
        if (this->tileLength == 0) {
            this->tileLength = 1;
        }
        this->value = tilingData->value;

        // 设置每个核的 Global Memory 起始地址（关键的多核切分逻辑）
        inputGM.SetGlobalBuffer((__gm__ DT_X*)input + start, this->blockLength);
        x1GM.SetGlobalBuffer((__gm__ DT_X*)x1 + start, this->blockLength);
        x2GM.SetGlobalBuffer((__gm__ DT_X*)x2 + start, this->blockLength);
        outputGM.SetGlobalBuffer((__gm__ DT_X*)y + start, this->blockLength);

        // 为三条 VECIN 队列与一条 VECOUT 队列分配 UB 内存
        pipe.InitBuffer(inputQueue, BUFFER_NUM, this->tileLength * sizeof(DT_X));
        pipe.InitBuffer(x1Queue, BUFFER_NUM, this->tileLength * sizeof(DT_X));
        pipe.InitBuffer(x2Queue, BUFFER_NUM, this->tileLength * sizeof(DT_X));
        pipe.InitBuffer(outputQueue, BUFFER_NUM, this->tileLength * sizeof(DT_X));
        // 两块 VECCALC 临时 Tensor：x1*x2 乘积 与 value 广播
        pipe.InitBuffer(tmpMulBuf, this->tileLength * sizeof(DT_X));
        pipe.InitBuffer(tmpValueBuf, this->tileLength * sizeof(DT_X));
    }

    __aicore__ inline void Process()
    {
        // 按块推进直至覆盖每核全部数据（tileLength 不整除时末块收敛），
        // 保证任意形状下尾部数据不丢失
        for (int64_t offset = 0; offset < static_cast<int64_t>(this->blockLength); offset += this->tileLength) {
            const int64_t remaining = static_cast<int64_t>(this->blockLength) - offset;
            const int32_t count = remaining < this->tileLength ? static_cast<int32_t>(remaining)
                                                               : this->tileLength;
            const int32_t progress = static_cast<int32_t>(offset / this->tileLength);
            CopyIn(progress, count);
            Compute(count);
            CopyOut(progress, count);
        }
    }

private:
    __aicore__ inline void CopyIn(int32_t progress, int32_t count)
    {
        // 三条 VECIN 队列的编排：三次 AllocTensor / DataCopy / EnQue
        LocalTensor<DT_X> inputLocal = inputQueue.AllocTensor<DT_X>();
        LocalTensor<DT_X> x1Local = x1Queue.AllocTensor<DT_X>();
        LocalTensor<DT_X> x2Local = x2Queue.AllocTensor<DT_X>();
        DataCopy(inputLocal, inputGM[progress * this->tileLength], count);
        DataCopy(x1Local, x1GM[progress * this->tileLength], count);
        DataCopy(x2Local, x2GM[progress * this->tileLength], count);
        inputQueue.EnQue(inputLocal);
        x1Queue.EnQue(x1Local);
        x2Queue.EnQue(x2Local);
    }

    __aicore__ inline void Compute(int32_t count)
    {
        // 按序 DeQue 三路输入
        LocalTensor<DT_X> inputLocal = inputQueue.DeQue<DT_X>();
        LocalTensor<DT_X> x1Local = x1Queue.DeQue<DT_X>();
        LocalTensor<DT_X> x2Local = x2Queue.DeQue<DT_X>();
        LocalTensor<DT_X> yLocal = outputQueue.AllocTensor<DT_X>();
        LocalTensor<DT_X> tmpMul = tmpMulBuf.Get<DT_X>();
        LocalTensor<DT_X> tmpValue = tmpValueBuf.Get<DT_X>();

        // 复合计算：y = input + value * x1 * x2
        AscendC::Mul(tmpMul, x1Local, x2Local, count);                    // x1 * x2
        AscendC::Duplicate<DT_X>(tmpValue, (DT_X)this->value, count);     // value 广播
        AscendC::Mul(tmpMul, tmpMul, tmpValue, count);                    // value * x1 * x2
        AscendC::Add(yLocal, inputLocal, tmpMul, count);                  // input + value * x1 * x2

        outputQueue.EnQue<DT_X>(yLocal);
        inputQueue.FreeTensor(inputLocal);
        x1Queue.FreeTensor(x1Local);
        x2Queue.FreeTensor(x2Local);
    }

    __aicore__ inline void CopyOut(int32_t progress, int32_t count)
    {
        LocalTensor<DT_X> yLocal = outputQueue.DeQue<DT_X>();
        DataCopy(outputGM[progress * this->tileLength], yLocal, count);
        outputQueue.FreeTensor(yLocal);
    }

private:
    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueue;
    TQue<QuePosition::VECIN, BUFFER_NUM> x1Queue;
    TQue<QuePosition::VECIN, BUFFER_NUM> x2Queue;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outputQueue;
    TBuf<TPosition::VECCALC> tmpMulBuf;   // 临时 Tensor：x1 * x2 的乘积
    TBuf<TPosition::VECCALC> tmpValueBuf; // 临时 Tensor：属性 value 的广播

    GlobalTensor<DT_X> inputGM;
    GlobalTensor<DT_X> x1GM;
    GlobalTensor<DT_X> x2GM;
    GlobalTensor<DT_X> outputGM;

    uint32_t blockLength; // 每核处理的元素数
    uint32_t tileNum;     // 单核内分块数
    uint32_t tileLength;  // 单核内每块元素数
    float value;          // 属性：乘积缩放系数
};

} // namespace NsAddcmul
#endif // ADDCMUL_H
