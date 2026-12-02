/*!
 * \file leakyrelu.h
 * \brief Leakyrelu 算子 kernel 类定义
 *
 * 计算公式：y = max(x, 0) + negativeSlope * min(x, 0)
 * 与 ReLU 等单指令算子不同，需要临时 Tensor 完成 Duplicate / Max / Min / Muls / Add 复合计算。
 * 一条 TQue<VECIN> 队列（x）+ 一条 TQue<VECOUT> 队列（y），
 * 两块 TBuf<VECCALC> 临时 Tensor（零广播 zeroBuf、负半轴结果 negBuf）：
 * 正半轴 Max 结果直接写入 VECOUT 队列的 AllocTensor 结果，
 * 负半轴 Min 结果写入 negBuf 后由 Muls 原位复用，仅两块临时即可完成计算。
 */

#ifndef LEAKYRELU_H
#define LEAKYRELU_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "leakyrelu_tiling_data.h"
#include "leakyrelu_tiling_key.h"

namespace NsLeakyrelu {

using namespace AscendC;

constexpr int32_t BUFFER_NUM = 2; // 每队列 buffer 块数（双缓冲）

template <typename DT_X>
class Leakyrelu {
public:
    __aicore__ inline Leakyrelu() {}

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, const LeakyreluTilingData* tilingData)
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
        // 属性 negativeSlope 经 tilingData 下发到 kernel 侧
        this->negativeSlope = tilingData->negativeSlope;

        // 设置每个核的 Global Memory 起始地址（关键的多核切分逻辑）
        xGM.SetGlobalBuffer((__gm__ DT_X*)x + start, this->blockLength);
        yGM.SetGlobalBuffer((__gm__ DT_X*)y + start, this->blockLength);

        // 为 VECIN 与 VECOUT 队列分配 UB 内存
        pipe.InitBuffer(inQueueX, BUFFER_NUM, this->tileLength * sizeof(DT_X));
        pipe.InitBuffer(outQueueY, BUFFER_NUM, this->tileLength * sizeof(DT_X));
        // 两块 VECCALC 临时 Tensor：0 广播 与 负半轴结果（Muls 原位复用）
        pipe.InitBuffer(zeroBuf, this->tileLength * sizeof(DT_X));
        pipe.InitBuffer(negBuf, this->tileLength * sizeof(DT_X));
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
        LocalTensor<DT_X> xLocal = inQueueX.AllocTensor<DT_X>();
        DataCopy(xLocal, xGM[progress * this->tileLength], count);
        inQueueX.EnQue(xLocal);
    }

    __aicore__ inline void Compute(int32_t count)
    {
        LocalTensor<DT_X> xLocal = inQueueX.DeQue<DT_X>();
        LocalTensor<DT_X> yLocal = outQueueY.AllocTensor<DT_X>();
        LocalTensor<DT_X> zero = zeroBuf.Get<DT_X>();
        LocalTensor<DT_X> neg = negBuf.Get<DT_X>();

        // 复合计算：y = max(x, 0) + negativeSlope * min(x, 0)
        AscendC::Duplicate<DT_X>(zero, (DT_X)0, count);           // 标量 0 广播
        AscendC::Max(yLocal, xLocal, zero, count);                // 正半轴：max(x, 0) 直接写入 VECOUT 的 yLocal
        AscendC::Min(neg, xLocal, zero, count);                   // 负半轴：min(x, 0) 写入 negBuf
        AscendC::Muls(neg, neg, this->negativeSlope, count);      // α * min(x, 0)，原位复用 negBuf
        AscendC::Add(yLocal, yLocal, neg, count);                 // max(x, 0) + α * min(x, 0)

        outQueueY.EnQue<DT_X>(yLocal);
        inQueueX.FreeTensor(xLocal);
    }

    __aicore__ inline void CopyOut(int32_t progress, int32_t count)
    {
        LocalTensor<DT_X> yLocal = outQueueY.DeQue<DT_X>();
        DataCopy(yGM[progress * this->tileLength], yLocal, count);
        outQueueY.FreeTensor(yLocal);
    }

private:
    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> inQueueX;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outQueueY;
    TBuf<TPosition::VECCALC> zeroBuf; // 临时 Tensor：标量 0 的广播
    TBuf<TPosition::VECCALC> negBuf;  // 临时 Tensor：负半轴结果（Min 后被 Muls 原位复用）

    GlobalTensor<DT_X> xGM;
    GlobalTensor<DT_X> yGM;

    uint32_t blockLength; // 每核处理的元素数
    uint32_t tileNum;     // 单核内分块数
    uint32_t tileLength;  // 单核内每块元素数
    float negativeSlope;  // 属性：负半轴斜率 α
};

} // namespace NsLeakyrelu
#endif // LEAKYRELU_H
