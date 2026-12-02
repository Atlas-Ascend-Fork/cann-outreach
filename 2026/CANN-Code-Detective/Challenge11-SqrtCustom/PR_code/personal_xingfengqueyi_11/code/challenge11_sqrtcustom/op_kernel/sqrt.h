/*!
 * \file sqrt.h
 * \brief Sqrt 算子 kernel 类定义
 *
 * 单输入逐元素算子：y[i] = sqrt(x[i])（约束 x[i] >= 0）
 * 一条 TQue<VECIN> 队列（x）+ 一条 TQue<VECOUT> 队列（y），
 * 无 TBuf 临时 Tensor，kernel 内通过 AscendC::Sqrt 指令逐元素计算平方根。
 */

#ifndef SQRT_H
#define SQRT_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "sqrt_tiling_data.h"
#include "sqrt_tiling_key.h"

namespace NsSqrt {

using namespace AscendC;

constexpr int32_t BUFFER_NUM = 2; // 每队列 buffer 块数（双缓冲）

template <typename DT_X>
class Sqrt {
public:
    __aicore__ inline Sqrt() {}

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, const SqrtTilingData* tilingData)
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

        // 设置每个核的 Global Memory 起始地址（关键的多核切分逻辑）
        xGM.SetGlobalBuffer((__gm__ DT_X*)x + start, this->blockLength);
        yGM.SetGlobalBuffer((__gm__ DT_X*)y + start, this->blockLength);

        // 为 VECIN 与 VECOUT 队列分配 UB 内存
        pipe.InitBuffer(xQueue, BUFFER_NUM, this->tileLength * sizeof(DT_X));
        pipe.InitBuffer(yQueue, BUFFER_NUM, this->tileLength * sizeof(DT_X));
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
        LocalTensor<DT_X> xLocal = xQueue.AllocTensor<DT_X>();
        DataCopy(xLocal, xGM[progress * this->tileLength], count);
        xQueue.EnQue(xLocal);
    }

    __aicore__ inline void Compute(int32_t count)
    {
        LocalTensor<DT_X> xLocal = xQueue.DeQue<DT_X>();
        LocalTensor<DT_X> yLocal = yQueue.AllocTensor<DT_X>();
        // 逐元素平方根：y = sqrt(x)，输入约束 x >= 0
        AscendC::Sqrt(yLocal, xLocal, count);
        yQueue.EnQue<DT_X>(yLocal);
        xQueue.FreeTensor(xLocal);
    }

    __aicore__ inline void CopyOut(int32_t progress, int32_t count)
    {
        LocalTensor<DT_X> yLocal = yQueue.DeQue<DT_X>();
        DataCopy(yGM[progress * this->tileLength], yLocal, count);
        yQueue.FreeTensor(yLocal);
    }

private:
    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> xQueue;
    TQue<QuePosition::VECOUT, BUFFER_NUM> yQueue;

    GlobalTensor<DT_X> xGM;
    GlobalTensor<DT_X> yGM;

    uint32_t blockLength; // 每核处理的元素数
    uint32_t tileNum;     // 单核内分块数
    uint32_t tileLength;  // 单核内每块元素数
};

} // namespace NsSqrt
#endif // SQRT_H
