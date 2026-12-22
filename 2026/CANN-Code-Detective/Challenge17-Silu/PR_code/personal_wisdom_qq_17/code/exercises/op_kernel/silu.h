/*!
 * \file silu.h
 * \brief Silu kernel（wisdom_qq 独立实现，差异化技术路线）
 *
 * 计算 y = x · sigmoid(x)，单输入单输出，输入输出同 dtype（fp32 / fp16）、
 * 同形状，ND 布局。
 *
 * 本实现路线：
 *   1) 两条队列（x VECIN + y VECOUT）双缓冲 Double Buffer，无临时
 *      Tensor / TBuf，UB 预算仅 2 队列 × BUFFER_NUM × sizeof(T)
 *      （fp32 16B/元素、fp16 8B/元素），单核可承载更大的 tile；
 *   2) **输出 Tensor 直接复用为中间结果**：Sigmoid 结果直接落在 y 的
 *      VECOUT 缓冲上，随后 Mul 原地读 y（dst 与第一源操作数同一块
 *      LocalTensor，与第 16 期 PASS 的原地 Max 同款别名模式），
 *      全程只有 x 进、y 出两块缓冲；
 *   3) 大 tile 窗口切分（差异化）：单核目标 32768 元素，窗口与 tile
 *      按 512 元素粒度对齐；对齐段 DataCopy 快路径、尾段 DataCopyPad
 *      只搬运 cnt*sizeof(T) 有效字节；
 *   4) 指令链最短：Sigmoid（1 条）+ Mul（1 条），每元素两次向量访存；
 *   5) tilingKey 按 dtype 选择 half / float 模板实例（ASCENDC_TPL_SEL），
 *      workspace 为 0。
 */

#ifndef SILU_H
#define SILU_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "silu_tiling_data.h"
#include "silu_tiling_key.h"

namespace NsSilu {

using namespace AscendC;

constexpr int32_t BUFFER_NUM = 2;
constexpr int64_t GRAN_ELEMS = 512;   /* 窗口/tile 的 512 元素对齐粒度 */
constexpr int64_t COPY_ALIGN_BYTES = 32;

template <typename T>
class Silu {
public:
    __aicore__ inline Silu(){};

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, const SiluTilingData* tilingData)
    {
        int64_t total = static_cast<int64_t>(tilingData->totalNum);
        int64_t rank = static_cast<int64_t>(GetBlockIdx());
        winBase_ = rank * static_cast<int64_t>(tilingData->blockFactor);
        winSize_ = 0;
        if (winBase_ < total) {
            int64_t rest = total - winBase_;
            int64_t span = static_cast<int64_t>(tilingData->blockFactor);
            winSize_ = rest < span ? rest : span;
        }
        tileSpan_ = static_cast<uint32_t>(tilingData->ubFactor);

        inputGMX.SetGlobalBuffer((__gm__ T*)x, total);
        outputGMY.SetGlobalBuffer((__gm__ T*)y, total);

        /* 2 条队列 × BUFFER_NUM × sizeof(T)：无临时缓冲，UB 预算最省 */
        pipe.InitBuffer(inputQueueX, BUFFER_NUM, tileSpan_ * sizeof(T));
        pipe.InitBuffer(outputQueueY, BUFFER_NUM, tileSpan_ * sizeof(T));
    }

    __aicore__ inline void Process()
    {
        if (winSize_ <= 0 || tileSpan_ <= 0) {
            return;
        }
        for (int64_t off = 0; off < winSize_; off += tileSpan_) {
            int64_t rest = winSize_ - off;
            uint32_t cnt = rest < static_cast<int64_t>(tileSpan_) ? static_cast<uint32_t>(rest) : tileSpan_;
            CopyIn(winBase_ + off, cnt);
            Compute(cnt);
            CopyOut(winBase_ + off, cnt);
        }
    }

private:
    __aicore__ inline bool CopyAligned(int64_t gmOff, uint32_t cnt) const
    {
        return (gmOff * static_cast<int64_t>(sizeof(T))) % COPY_ALIGN_BYTES == 0 &&
               (static_cast<int64_t>(cnt) * static_cast<int64_t>(sizeof(T))) % COPY_ALIGN_BYTES == 0;
    }

    __aicore__ inline void CopyIn(int64_t gmOff, uint32_t cnt)
    {
        LocalTensor<T> lx = inputQueueX.template AllocTensor<T>();
        if (CopyAligned(gmOff, cnt)) {
            DataCopy(lx, inputGMX[gmOff], cnt);
        } else {
            /* 尾段：DataCopyPad 只搬运 cnt*sizeof(T) 有效字节，不越界 */
            DataCopyExtParams tail;
            tail.blockCount = 1;
            tail.blockLen = cnt * static_cast<uint32_t>(sizeof(T));
            tail.srcStride = 0;
            tail.dstStride = 0;
            DataCopyPadExtParams<T> padCfg;
            padCfg.isPad = false;
            padCfg.leftPadding = 0;
            padCfg.rightPadding = 0;
            DataCopyPad(lx, inputGMX[gmOff], tail, padCfg);
        }
        inputQueueX.template EnQue<T>(lx);
    }

    __aicore__ inline void Compute(uint32_t cnt)
    {
        LocalTensor<T> lx = inputQueueX.template DeQue<T>();
        LocalTensor<T> ly = outputQueueY.template AllocTensor<T>();

        /* 两步复合，输出 Tensor 复用为中间结果，无需 TBuf：
         * 1) ly = sigmoid(x)
         * 2) ly = ly * x（原地读 ly，dst 与第一源操作数同块） */
        Sigmoid<T>(ly, lx, cnt);
        Mul<T>(ly, ly, lx, cnt);

        outputQueueY.template EnQue<T>(ly);
        inputQueueX.template FreeTensor<T>(lx);
    }

    __aicore__ inline void CopyOut(int64_t gmOff, uint32_t cnt)
    {
        LocalTensor<T> ly = outputQueueY.template DeQue<T>();
        if (CopyAligned(gmOff, cnt)) {
            DataCopy(outputGMY[gmOff], ly, cnt);
        } else {
            DataCopyExtParams tail;
            tail.blockCount = 1;
            tail.blockLen = cnt * static_cast<uint32_t>(sizeof(T));
            tail.srcStride = 0;
            tail.dstStride = 0;
            DataCopyPad(outputGMY[gmOff], ly, tail);
        }
        outputQueueY.template FreeTensor<T>(ly);
    }

private:
    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueueX;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outputQueueY;

    GlobalTensor<T> inputGMX;
    GlobalTensor<T> outputGMY;

    int64_t winBase_ = 0;
    int64_t winSize_ = 0;
    uint32_t tileSpan_ = 0;
};

} // namespace NsSilu
#endif // SILU_H
