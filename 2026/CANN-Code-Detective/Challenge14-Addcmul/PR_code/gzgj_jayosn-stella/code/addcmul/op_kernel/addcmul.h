/*!
 * \file addcmul.h
 * \brief Addcmul 算子 kernel 类定义
 *        y = input + value * x1 * x2
 *
 * 实现要点：
 * 1. 三输入双缓冲流水（VECIN x3 + VECOUT x1）；
 * 2. CopyIn/CopyOut 全部走 DataCopyPad：尾块 currentNum 不足对齐单位时按真实
 *    字节数搬运，不越界读 GM、不越界写 GM（对齐段由 tiling 保证起始地址对齐）；
 * 3. float 路径直通计算（value=0.5 为 2 的幂，无舍入误差）；
 * 4. half 路径升 float 计算、单次舍入回 half（对齐 reference.py 的 float64
 *    中间计算语义），避免逐元素 half 舍入累积差（WA 0.49% 根因之一）。
 */

#ifndef ADDCMUL_H
#define ADDCMUL_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "addcmul_tiling_data.h"
#include "addcmul_tiling_key.h"

namespace NsAddcmul {

using namespace AscendC;

constexpr int32_t BUFFER_NUM = 2;

template <typename T>
class Addcmul {
public:
    __aicore__ inline Addcmul() {}

    __aicore__ inline void Init(GM_ADDR input, GM_ADDR x1, GM_ADDR x2, GM_ADDR y, const AddcmulTilingData* tilingData)
    {
        const int64_t blockFactor = tilingData->blockFactor;
        const int64_t ubFactor = tilingData->ubFactor;
        totalNum_ = tilingData->totalNum;
        value_ = static_cast<T>(tilingData->value);
        startOffset_ = static_cast<int64_t>(GetBlockIdx()) * blockFactor;
        ubLength_ = ubFactor;

        // 本核实际负责元素数：常规为 blockFactor，尾核收敛，空核为 0（不进入循环）
        remainingInit_ = totalNum_ - startOffset_;
        if (remainingInit_ > blockFactor) {
            remainingInit_ = blockFactor;
        }

        inputGM.SetGlobalBuffer((__gm__ T *)input);
        x1GM.SetGlobalBuffer((__gm__ T *)x1);
        x2GM.SetGlobalBuffer((__gm__ T *)x2);
        yGM.SetGlobalBuffer((__gm__ T *)y);

        pipe_ = TPipe();
        const int32_t ubBytes = static_cast<int32_t>(ubFactor * sizeof(T));
        pipe_.InitBuffer(inputQueueIn, BUFFER_NUM, ubBytes);
        pipe_.InitBuffer(inputQueueX1, BUFFER_NUM, ubBytes);
        pipe_.InitBuffer(inputQueueX2, BUFFER_NUM, ubBytes);
        pipe_.InitBuffer(outputQueueY, BUFFER_NUM, ubBytes);
        // half 高精度路径的 float 草稿缓冲（float 实例不使用但统一分配，UB 富余）
        pipe_.InitBuffer(bufferTmpF1_, static_cast<int32_t>(ubFactor * sizeof(float)));
        pipe_.InitBuffer(bufferTmpF2_, static_cast<int32_t>(ubFactor * sizeof(float)));
    }

    __aicore__ inline void Process()
    {
        int64_t remaining = remainingInit_;
        int64_t offset = startOffset_;
        while (remaining > 0) {
            int64_t currentNum = remaining < ubLength_ ? remaining : ubLength_;
            CopyIn(offset, currentNum);
            Compute(currentNum);
            CopyOut(offset, currentNum);
            offset += currentNum;
            remaining -= currentNum;
        }
    }

private:
    __aicore__ inline void CopyIn(int64_t offset, int64_t currentNum)
    {
        LocalTensor<T> inLocal = inputQueueIn.AllocTensor<T>();
        LocalTensor<T> x1Local = inputQueueX1.AllocTensor<T>();
        LocalTensor<T> x2Local = inputQueueX2.AllocTensor<T>();

        DataCopyExtParams copyParams{1, static_cast<uint32_t>(currentNum * sizeof(T)), 0, 0, 0};
        DataCopyPadExtParams<T> padParams{true, 0, 0, 0};
        DataCopyPad(inLocal, inputGM[offset], copyParams, padParams);
        DataCopyPad(x1Local, x1GM[offset], copyParams, padParams);
        DataCopyPad(x2Local, x2GM[offset], copyParams, padParams);

        inputQueueIn.EnQue(inLocal);
        inputQueueX1.EnQue(x1Local);
        inputQueueX2.EnQue(x2Local);
    }

    __aicore__ inline void Compute(int64_t currentNum)
    {
        LocalTensor<T> inLocal = inputQueueIn.DeQue<T>();
        LocalTensor<T> x1Local = inputQueueX1.DeQue<T>();
        LocalTensor<T> x2Local = inputQueueX2.DeQue<T>();
        LocalTensor<T> yLocal = outputQueueY.AllocTensor<T>();

        CalcBody(inLocal, x1Local, x2Local, yLocal, currentNum);

        outputQueueY.EnQue(yLocal);
        inputQueueIn.FreeTensor(inLocal);
        inputQueueX1.FreeTensor(x1Local);
        inputQueueX2.FreeTensor(x2Local);
    }

    // float：直通计算（全程无多余舍入）
    __aicore__ inline void CalcBody(LocalTensor<float> inLocal, LocalTensor<float> x1Local,
                                    LocalTensor<float> x2Local, LocalTensor<float> yLocal,
                                    int64_t currentNum)
    {
        Mul(yLocal, x1Local, x2Local, currentNum);
        Muls(yLocal, yLocal, value_, currentNum);
        PipeBarrier<PIPE_V>();  // patch1: 显式同流水屏障，防止 Muls 结果未退役即被 Add 读取（补 cce-auto-sync 漏插）
        Add(yLocal, inLocal, yLocal, currentNum);
    }

    // half：升 float 计算，仅最终单次舍入（对齐 reference.py float64 中间计算语义）
    __aicore__ inline void CalcBody(LocalTensor<half> inLocal, LocalTensor<half> x1Local,
                                    LocalTensor<half> x2Local, LocalTensor<half> yLocal,
                                    int64_t currentNum)
    {
        LocalTensor<float> f1 = bufferTmpF1_.Get<float>();
        LocalTensor<float> f2 = bufferTmpF2_.Get<float>();
        Cast(f1, x1Local, RoundMode::CAST_NONE, currentNum);          // x1 -> float
        Cast(f2, x2Local, RoundMode::CAST_NONE, currentNum);          // x2 -> float
        Mul(f1, f1, f2, currentNum);                                  // f1 = x1*x2
        Muls(f1, f1, static_cast<float>(value_), currentNum);         // f1 *= value
        Cast(f2, inLocal, RoundMode::CAST_NONE, currentNum);          // 复用 f2 = float(input)
        PipeBarrier<PIPE_V>();  // patch1: Add 读取 Muls 输出 f1 前强制屏障
        Add(f1, f2, f1, currentNum);                                  // f1 = input + value*x1*x2
        Cast(yLocal, f1, RoundMode::CAST_RINT, currentNum);           // 单次舍入回 half
    }

    __aicore__ inline void CopyOut(int64_t offset, int64_t currentNum)
    {
        LocalTensor<T> yLocal = outputQueueY.DeQue<T>();

        DataCopyExtParams copyParams{1, static_cast<uint32_t>(currentNum * sizeof(T)), 0, 0, 0};
        DataCopyPad(yGM[offset], yLocal, copyParams);

        outputQueueY.FreeTensor(yLocal);
    }

private:
    TPipe pipe_;
    TQue<TPosition::VECIN, BUFFER_NUM>  inputQueueIn;
    TQue<TPosition::VECIN, BUFFER_NUM>  inputQueueX1;
    TQue<TPosition::VECIN, BUFFER_NUM>  inputQueueX2;
    TQue<TPosition::VECOUT, BUFFER_NUM> outputQueueY;
    TBuf<TPosition::VECCALC>            bufferTmpF1_;
    TBuf<TPosition::VECCALC>            bufferTmpF2_;

    GlobalTensor<T> inputGM;
    GlobalTensor<T> x1GM;
    GlobalTensor<T> x2GM;
    GlobalTensor<T> yGM;

    int64_t totalNum_      = 0;
    int64_t startOffset_   = 0;
    int64_t remainingInit_ = 0;
    int64_t ubLength_      = 0;
    T       value_         = static_cast<T>(0);
};

} // namespace NsAddcmul
#endif // ADDCMUL_H