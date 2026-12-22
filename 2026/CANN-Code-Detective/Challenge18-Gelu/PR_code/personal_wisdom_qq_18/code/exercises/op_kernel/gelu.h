/*!
 * \file gelu.h
 * \brief Gelu kernel（wisdom_qq 独立实现，差异化技术路线）
 *
 * 计算 y = 0.5 · x · (1 + tanh(sqrt(2/pi) · (x + 0.044715 · x³)))，
 * tanh 近似（tanh approximation），单输入单输出，输入输出同 dtype
 * （fp32 / fp16）、同形状，ND 布局。
 *
 * 本实现路线：
 *   1) **标量指令替代常量向量广播（差异化）**：多项式常量 0.044715 /
 *      sqrt(2/pi) / 1 / 0.5 全部经 Muls/Adds 标量指令注入，无需
 *      Duplicate 常量向量，比官方提示的"常量向量在一块临时 Tensor 上
 *      依次复用"少一类缓冲，指令链 9 条；
 *   2) 两块 TBuf<VECCALC> 交替复用：tbA 做多项式累加器
 *      （x³ → 加权 → +x → 缩放），tbB 承接 Tanh 结果（dst≠src，
 *      规避一元 API 原地别名的不确定语义）；Tanh 结果 Adds +1 后
 *      与 x 相乘，最后 Muls 0.5 直写 y 的 VECOUT 缓冲；
 *   3) 两条队列（x VECIN + y VECOUT）双缓冲 Double Buffer，
 *      UB 预算 2 队列 × BUFFER_NUM × sizeof(T) + 2 块 sizeof(T)；
 *   4) 大 tile 窗口切分（差异化）：单核目标 32768 元素，窗口与 tile
 *      按 512 元素粒度对齐；对齐段 DataCopy 快路径、尾段 DataCopyPad
 *      只搬运 cnt*sizeof(T) 有效字节；
 *   5) tilingKey 按 dtype 选择 half / float 模板实例（ASCENDC_TPL_SEL），
 *      workspace 为 0。
 */

#ifndef GELU_H
#define GELU_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "gelu_tiling_data.h"
#include "gelu_tiling_key.h"

namespace NsGelu {

using namespace AscendC;

constexpr int32_t BUFFER_NUM = 2;
constexpr int64_t GRAN_ELEMS = 512;   /* 窗口/tile 的 512 元素对齐粒度 */
constexpr int64_t COPY_ALIGN_BYTES = 32;

/* tanh 近似常量（float 精度给出，经 Muls/Adds 标量注入） */
constexpr float GELU_C3      = 0.044715f;        /* x³ 系数 */
constexpr float GELU_CSCALE  = 0.7978845608028654f; /* sqrt(2/pi) */
constexpr float GELU_CADD    = 1.0f;             /* 1 + tanh(...) 的 1 */
constexpr float GELU_CHALF   = 0.5f;             /* 0.5 · x · (...) 的 0.5 */

template <typename T>
class Gelu {
public:
    __aicore__ inline Gelu(){};

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, const GeluTilingData* tilingData)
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

        /* 2 条队列 × BUFFER_NUM × sizeof(T) + 2 块 VECCALC × sizeof(T) */
        pipe.InitBuffer(inputQueueX, BUFFER_NUM, tileSpan_ * sizeof(T));
        pipe.InitBuffer(outputQueueY, BUFFER_NUM, tileSpan_ * sizeof(T));
        pipe.InitBuffer(tbA_, tileSpan_ * sizeof(T));  /* TBuf 重载：无队列深度参数 */
        pipe.InitBuffer(tbB_, tileSpan_ * sizeof(T));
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
        LocalTensor<T> tbA = tbA_.Get<T>();
        LocalTensor<T> tbB = tbB_.Get<T>();

        /* 9 条指令全链路复合（标量常量经 Muls/Adds 注入，无常量向量）：
         * 1) tbA = x²         2) tbA = x³          3) tbA = 0.044715·x³
         * 4) tbA = x + 0.044715·x³                 5) tbA = sqrt(2/pi)·tbA
         * 6) tbB = tanh(tbA)（dst≠src，规避一元 API 原地别名）
         * 7) tbB = 1 + tbB    8) tbB = tbB·x（原地读 tbB）
         * 9) ly = 0.5·tbB（直写 VECOUT 缓冲） */
        Mul<T>(tbA, lx, lx, cnt);
        Mul<T>(tbA, tbA, lx, cnt);
        Muls<T>(tbA, tbA, static_cast<T>(GELU_C3), cnt);
        Add<T>(tbA, tbA, lx, cnt);
        Muls<T>(tbA, tbA, static_cast<T>(GELU_CSCALE), cnt);
        Tanh<T>(tbB, tbA, cnt);
        Adds<T>(tbB, tbB, static_cast<T>(GELU_CADD), cnt);
        Mul<T>(tbB, tbB, lx, cnt);
        Muls<T>(ly, tbB, static_cast<T>(GELU_CHALF), cnt);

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
    TBuf<QuePosition::VECCALC> tbA_;
    TBuf<QuePosition::VECCALC> tbB_;

    GlobalTensor<T> inputGMX;
    GlobalTensor<T> outputGMY;

    int64_t winBase_ = 0;
    int64_t winSize_ = 0;
    uint32_t tileSpan_ = 0;
};

} // namespace NsGelu
#endif // GELU_H
