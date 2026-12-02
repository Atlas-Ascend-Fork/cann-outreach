/*!
 * \file less_equal.h
 * \brief LessEqual 算子 kernel 类定义
 *
 * y = (x1 <= x2)，输出 bool（1 字节/元素）。
 * 数据通路：Compare(LE) 生成按位掩码 -> Select 在 half/float 上选出 1/0 -> Cast 到 uint8。
 *
 * 多核与尾块处理：
 *  - 每核元素数 blockLength 按 64 元素向上对齐；最后一核按剩余元素数收尾。
 *  - 单核内 tileLength 也按 64 元素向上对齐；最后一块按剩余元素数收尾。
 *  - 64 元素对齐可同时满足输入 float32/float16 与输出 uint8 的 DataCopy
 *    32 字节对齐要求，也满足 Compare/Select 等向量指令的最小计数粒度。
 *  - 当总长度本身不是 64 的倍数时，末尾不足 64 元素的残块走标量搬移 +
 *    向量计算路径，规避 DataCopy 对非对齐长度静默向下取整导致漏数据。
 */

#ifndef LESS_EQUAL_H
#define LESS_EQUAL_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "less_equal_tiling_data.h"
#include "less_equal_tiling_key.h"

namespace NsLessEqual {

using namespace AscendC;

constexpr int32_t BUFFER_NUM = 1;

template <typename DT_X>
class LessEqual {
public:
    __aicore__ inline LessEqual() {}

    __aicore__ inline void Init(GM_ADDR x1, GM_ADDR x2, GM_ADDR y, const LessEqualTilingData* tilingData)
    {
        this->totalLength = tilingData->totalLength;
        this->tileNum = tilingData->tileNum > 0 ? tilingData->tileNum : 1;

        int64_t numBlocks = static_cast<int64_t>(AscendC::GetBlockNum());
        if (numBlocks < 1) {
            numBlocks = 1;
        }
        // blockLength 按 64 元素对齐，避免任意核数下 DataCopy 非对齐截断
        this->blockLength = CeilAlign(CeilDiv(this->totalLength, numBlocks), ALIGN_ELEMS);
        if (this->blockLength < ALIGN_ELEMS) {
            this->blockLength = ALIGN_ELEMS;
        }

        int64_t blockIdx = static_cast<int64_t>(AscendC::GetBlockIdx());
        int64_t offset = blockIdx * this->blockLength;
        int64_t remaining = this->totalLength - offset;
        // 最后一核按剩余长度收尾；多余核（offset 越界）不参与计算
        this->curBlockLength = 0;
        if (remaining > 0) {
            this->curBlockLength = remaining < this->blockLength ? remaining : this->blockLength;
        }

        this->tileLength = CeilAlign(CeilDiv(this->blockLength, this->tileNum), ALIGN_ELEMS);
        this->loopCount = CeilDiv(this->blockLength, this->tileLength);

        inputGMX1.SetGlobalBuffer((__gm__ DT_X*)x1 + offset, this->blockLength);
        inputGMX2.SetGlobalBuffer((__gm__ DT_X*)x2 + offset, this->blockLength);
        outputGMY.SetGlobalBuffer((__gm__ uint8_t*)y + offset, this->blockLength);

        pipe.InitBuffer(inputQueueX1, BUFFER_NUM, this->tileLength * sizeof(DT_X));
        pipe.InitBuffer(inputQueueX2, BUFFER_NUM, this->tileLength * sizeof(DT_X));
        pipe.InitBuffer(outputQueueY, BUFFER_NUM, this->tileLength * sizeof(uint8_t));
        pipe.InitBuffer(maskBuf, this->tileLength / 8 + 32);
        pipe.InitBuffer(tvBuf, this->tileLength * sizeof(DT_X));
        pipe.InitBuffer(fvBuf, this->tileLength * sizeof(DT_X));
        pipe.InitBuffer(tmpBuf, this->tileLength * sizeof(DT_X));
        pipe.InitBuffer(halfBuf, this->tileLength * sizeof(half));
    }

    __aicore__ inline void Process()
    {
        if (this->curBlockLength <= 0) {
            return;
        }
        int64_t done = 0;
        for (int64_t i = 0; i < this->loopCount && done < this->curBlockLength; ++i) {
            int64_t n = this->tileLength;
            if (done + n > this->curBlockLength) {
                n = this->curBlockLength - done;
            }
            if (n <= 0) {
                break;
            }
            if ((n % ALIGN_ELEMS) == 0) {
                // 对齐块：走 DataCopy + 向量计算
                CopyIn(i, static_cast<uint32_t>(n));
                Compute(static_cast<uint32_t>(n));
                CopyOut(i, static_cast<uint32_t>(n));
            } else {
                // 非对齐尾块：标量搬移 + 向量计算，只回写有效元素
                ProcessUnalignedTail(done, static_cast<uint32_t>(n));
            }
            done += n;
        }
    }

private:
    static __aicore__ inline int64_t CeilDiv(int64_t a, int64_t b)
    {
        return b > 0 ? (a + b - 1) / b : 0;
    }

    static __aicore__ inline int64_t CeilAlign(int64_t a, int64_t align)
    {
        return CeilDiv(a, align) * align;
    }

    __aicore__ inline void CopyIn(int64_t progress, uint32_t n)
    {
        LocalTensor<DT_X> x1Local = inputQueueX1.AllocTensor<DT_X>();
        LocalTensor<DT_X> x2Local = inputQueueX2.AllocTensor<DT_X>();
        uint64_t off = static_cast<uint64_t>(progress * this->tileLength);
        DataCopy(x1Local, inputGMX1[off], n);
        DataCopy(x2Local, inputGMX2[off], n);
        inputQueueX1.EnQue(x1Local);
        inputQueueX2.EnQue(x2Local);
    }

    __aicore__ inline void Compute(uint32_t n)
    {
        LocalTensor<DT_X> x1Local = inputQueueX1.DeQue<DT_X>();
        LocalTensor<DT_X> x2Local = inputQueueX2.DeQue<DT_X>();
        LocalTensor<uint8_t> yLocal = outputQueueY.AllocTensor<uint8_t>();
        LocalTensor<uint8_t> mask = maskBuf.Get<uint8_t>();
        LocalTensor<DT_X> trueVal = tvBuf.Get<DT_X>();
        LocalTensor<DT_X> falseVal = fvBuf.Get<DT_X>();
        LocalTensor<DT_X> selVal = tmpBuf.Get<DT_X>();

        int32_t cnt = static_cast<int32_t>(n);

        AscendC::Compare(mask, x1Local, x2Local, CMPMODE::LE, n);
        AscendC::Duplicate(trueVal, static_cast<DT_X>(1), cnt);
        AscendC::Duplicate(falseVal, static_cast<DT_X>(0), cnt);
        AscendC::Select(selVal, mask, trueVal, falseVal, SELMODE::VSEL_TENSOR_TENSOR_MODE, n);

        if constexpr (sizeof(DT_X) == 2) {
            AscendC::Cast(yLocal, selVal, RoundMode::CAST_RINT, n);
        } else {
            LocalTensor<half> halfVal = halfBuf.Get<half>();
            AscendC::Cast(halfVal, selVal, RoundMode::CAST_NONE, n);
            AscendC::Cast(yLocal, halfVal, RoundMode::CAST_RINT, n);
        }

        outputQueueY.EnQue<uint8_t>(yLocal);
        inputQueueX1.FreeTensor(x1Local);
        inputQueueX2.FreeTensor(x2Local);
    }

    __aicore__ inline void CopyOut(int64_t progress, uint32_t n)
    {
        LocalTensor<uint8_t> yLocal = outputQueueY.DeQue<uint8_t>();
        uint64_t off = static_cast<uint64_t>(progress * this->tileLength);
        DataCopy(outputGMY[off], yLocal, n);
        outputQueueY.FreeTensor(yLocal);
    }

    // 处理末尾不足 64 元素的残块：用标量 GetValue 从 GM 取数填充对齐长度的 UB 缓冲，
    // 复用向量 Compare/Select/Cast 计算，再仅把有效 n 个元素标量写回 GM。
    __aicore__ inline void ProcessUnalignedTail(int64_t start, uint32_t n)
    {
        LocalTensor<DT_X> x1Local = inputQueueX1.AllocTensor<DT_X>();
        LocalTensor<DT_X> x2Local = inputQueueX2.AllocTensor<DT_X>();
        for (uint32_t k = 0; k < static_cast<uint32_t>(ALIGN_ELEMS); ++k) {
            uint32_t src = (k < n) ? k : 0;
            uint64_t idx = static_cast<uint64_t>(start + src);
            x1Local.SetValue(k, inputGMX1.GetValue(idx));
            x2Local.SetValue(k, inputGMX2.GetValue(idx));
        }
        inputQueueX1.EnQue(x1Local);
        inputQueueX2.EnQue(x2Local);

        Compute(static_cast<uint32_t>(ALIGN_ELEMS));

        LocalTensor<uint8_t> yLocal = outputQueueY.DeQue<uint8_t>();
        for (uint32_t k = 0; k < n; ++k) {
            outputGMY.SetValue(static_cast<uint64_t>(start + k), yLocal.GetValue(k));
        }
        outputQueueY.FreeTensor(yLocal);
    }

private:
    // 64 元素对齐：既满足输入(float32/float16)与输出(uint8) DataCopy 的 32 字节对齐，
    // 又满足 Compare/Select 等向量指令的最小计数粒度
    static constexpr int64_t ALIGN_ELEMS = 64;

    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueueX1;
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueueX2;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outputQueueY;
    TBuf<TPosition::VECCALC> maskBuf;
    TBuf<TPosition::VECCALC> tvBuf;
    TBuf<TPosition::VECCALC> fvBuf;
    TBuf<TPosition::VECCALC> tmpBuf;
    TBuf<TPosition::VECCALC> halfBuf;

    GlobalTensor<DT_X> inputGMX1;
    GlobalTensor<DT_X> inputGMX2;
    GlobalTensor<uint8_t> outputGMY;

    int64_t totalLength = 0;
    int64_t blockLength = 0;      // 每核对齐后的元素数
    int64_t curBlockLength = 0;   // 当前核实际处理的元素数（尾核可能更短）
    int64_t tileLength = 0;       // 单 tile 对齐后的元素数
    int64_t tileNum = 1;
    int64_t loopCount = 0;
};

} // namespace NsLessEqual
#endif // LESS_EQUAL_H
