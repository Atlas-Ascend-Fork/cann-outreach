/*!
 * \file softmax.h
 * \brief Softmax 算子 kernel 实现
 *
 * 张量按 dim 折叠为 [outer, axisLen, inner]：
 *   - inner == 1：末轴 softmax。每核处理连续行区间，按 tileRows 行一次搬入 UB，
 *     行内做 max -> exp -> sum -> 归一化（统一 float32 计算）。
 *   - inner >  1：非末轴 softmax。按 [axisLen, tileInner] 的列 tile 处理，
 *     沿 axis 方向分块搬入，三趟分别求 max、求 sum、归一化输出。
 */

/*
 * ============================ 与非规约算子的核心区别 ============================
 *
 * 对照 tanh.h（逐元素算子）可以看清 softmax 的所有特殊之处：
 *
 * 1. 逐元素算子的处理单位是“一段连续数据”，与维度无关；
 *    softmax 的处理单位是“沿某个轴的一整条数据”，必须先把维度折叠成
 *    [outer, axisLen, inner] 才能知道“哪些元素需要互相归约”。
 *
 * 2. 逐元素算子一次 CopyIn 就能算完；softmax 在 axisLen 方向上必须
 *    先把整条轴的数据都看一遍（求 max、求 sum），所以要么整条轴驻留 UB，
 *    要么像这里一样把输入读 3 遍（三趟遍历）。这是规约类算子的固有代价。
 *
 * 3. 逐元素算子用连续 DataCopy 即可；softmax 的 axis 方向往往非连续
 *    （inner > 1 时元素间间隔 innerSize），必须用带 srcStride/dstStride 的
 *    DataCopyPad 做跨步搬运——逐元素算子完全没有这个分支。
 *
 * 4. 逐元素算子不需要 UB 内的“行间距对齐”：数据连续，tileLength 本身已是
 *    32B 对齐。softmax 每行只有 axisLen 个元素，下一行必须从这里对齐到
 *    32B 边界开始（LpadT_ / LpadF_ / padInner_），否则跨步搬运会错位。
 *
 * 5. 逐元素算子用 TQue 的 EnQue/DeQue 让搬运和计算流水并行；
 *    softmax 因为同一块数据要在多趟之间反复读取，改用 TBuf + 显式
 *    PipeBarrier<PIPE_ALL>，牺牲流水换取“数据长期驻留”。所以这里看不到
 *    EnQue/DeQue，也基本没有双缓冲。
 *
 * 6. 逐元素算子直接按输入 dtype 计算；softmax 为了走 ReduceMax/ReduceSum
 *    并且保证数值精度，统一 Cast 到 float32 计算，最后 CAST_RINT 转回。
 */
#ifndef SOFTMAX_H
#define SOFTMAX_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "softmax_tiling_data.h"
#include "softmax_tiling_key.h"

namespace NsSoftmax {

using namespace AscendC;

constexpr int32_t REDUCE_TMP_ELEMS = 4096;  // ReduceMax 临时 buffer 元素数（float）
constexpr int32_t REDUCE_DST_ELEMS = 32;    // reduce 结果 buffer 元素数
// exp(x - max) 的初始累加值。softmax 必须用“负的最大浮点”而不是 -inf：
// 若某行全为极小值，accMax 保持 -inf 会让 x - max 得到 NaN。
constexpr float NUM_NEG_INF = -3.4028234663852886e+38f;
// 跨步 2D 搬运时单批 blockCount 的硬件隐式上限。超过 32 行会被静默丢弃，
// 表现为“部分行结果没更新”。逐元素算子的连续搬运没有这个限制。
constexpr int64_t MAX_STRIDED_ROWS = 32;

__aicore__ inline int64_t AlignUpI(int64_t a, int64_t b)
{
    return ((a + b - 1) / b) * b;
}

__aicore__ inline int64_t MinI(int64_t a, int64_t b)
{
    return a < b ? a : b;
}

/*
 * 单行 softmax（float32）：max -> exp(x-max) -> sum -> normalize
 *
 * 与 tanh.h 的 Compute() 对比：
 *   - tanh 是“读 xLocal -> 若干逐元素指令 -> 写 yLocal”，所有指令的 n 都是
 *     同一个 tileLength，不产生跨元素的依赖。
 *   - softmax 的 4 步之间存在跨元素依赖：第 2 步要等第 1 步整行归约出一个标量，
 *     第 4 步要等第 3 步整行求和。所以必须 ReduceMax/ReduceSum 这类“归约指令”，
 *     并且要先把标量取到标量寄存器（GetValue）再参与后续标量广播运算（Adds/Muls）。
 *   - 减 max 是数值稳定性措施（防止 exp 上溢），逐元素算子没有这个需求。
 *   - red 是归约结果 buffer（32 元素），tmp 是 ReduceMax/ReduceSum 内部使用的
 *     临时工作区（4096 元素）。这两个 buffer 是规约指令独有的开销，
 *     tanh 这类算子完全不需要。
 */
__aicore__ inline void SoftmaxRow(
    const LocalTensor<float>& row, int32_t n, const LocalTensor<float>& tmp, const LocalTensor<float>& red)
{
    // 1) 整行求最大值，red[0] 是标量结果（tmp 仅为指令内部临时空间）
    ReduceMax<float>(red, row, tmp, n, false);
    float mx = red.GetValue(0);
    // 2) x - max，整行逐元素减同一个标量（Adds 加负数即减）
    Adds(row, row, -mx, n);
    // 3) 逐元素 exp
    Exp(row, row, n);
    // 4) 整行求和，第二个模板参数 true 表示需要返回精确标量
    ReduceSum<float, true>(red, row, tmp, n);
    float sum = red.GetValue(0);
    // 5) 乘 1/sum 归一化（用乘法代替除法，向量指令更快）
    Muls(row, row, 1.0f / sum, n);
}

// ---------------------------------------------------------------------------
// 末轴 softmax（innerSize == 1）
// ---------------------------------------------------------------------------
/*
 * 末轴路径：这是 softmax 里“最接近逐元素算子”的一条路径，但仍有三点不同：
 *   - 分核单位是“行”而不是“元素”：一行必须整体落在同一个核上，
 *     否则核间要通信才能求 max/sum。所以按 rowsPerCore 切行，
 *     最后一个核可能分到不足 rowsPerCore 行（rowEnd_ 用 MinI 处理）。
 *   - UB 中每行按 32B 向上取整（LpadT_/LpadF_），行与行之间有 padding，
 *     因此不能当成一维连续数组；逐元素算子只关心总长度，无需拆行。
 *   - 用 TBuf 而非 TQue：同一块数据在 max/exp/sum 之间被反复读写，
 *     不需要 EnQue/DeQue 的流水语义。
 */
template <typename T>
class SoftmaxLastDim {
public:
    __aicore__ inline SoftmaxLastDim() {}

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, const SoftmaxTilingData* t)
    {
        // 按行分核：本核负责 [rowStart_, rowEnd_) 这个连续行区间
        int64_t blockIdx = static_cast<int64_t>(GetBlockIdx());
        rowStart_ = t->rowsPerCore * blockIdx;
        rowEnd_ = MinI(rowStart_ + t->rowsPerCore, t->numRows);
        // 核数多于行数时，尾部的核没有活干，必须把区间钳成空，否则会越界读写
        if (rowStart_ > t->numRows) {
            rowStart_ = t->numRows;
            rowEnd_ = t->numRows;
        }
        L_ = t->axisLen;
        tileRows_ = t->tileRows;
        // 关键：UB 中每行起始地址必须 32B 对齐，所以行宽要向上取整到 32B。
        // T 为 fp16/bf16 时 32B = 16 元素；计算用 float32 时 32B = 8 元素。
        // 两个 padding 不同，因为同一行在“T 视图”和“float32 视图”下宽度不同。
        int64_t alignT = 32 / static_cast<int64_t>(sizeof(T));
        LpadT_ = AlignUpI(L_, alignT);
        LpadF_ = AlignUpI(L_, 8);

        // 注意：这里没有像 tanh 那样用 blockLength * GetBlockIdx() 偏移，
        // 而是保存整块 GM 基址，在 CopyIn/CopyOut 里用行号 * L_ 手工算偏移。
        xGm_.SetGlobalBuffer((__gm__ T*)x);
        yGm_.SetGlobalBuffer((__gm__ T*)y);

        // fp16/bf16 需要额外的 T 类型输入/输出缓冲；fp32 直接复用 f32Buf_
        if constexpr (sizeof(T) != 4) {
            pipe_.InitBuffer(inBuf_, static_cast<uint32_t>(tileRows_ * LpadT_ * sizeof(T)));
            pipe_.InitBuffer(outBuf_, static_cast<uint32_t>(tileRows_ * LpadT_ * sizeof(T)));
        }
        pipe_.InitBuffer(f32Buf_, static_cast<uint32_t>(tileRows_ * LpadF_ * 4));
        // 规约专用的临时区：逐元素算子没有这两个 buffer
        pipe_.InitBuffer(tmpBuf_, static_cast<uint32_t>(REDUCE_TMP_ELEMS * 4));
        pipe_.InitBuffer(redBuf_, static_cast<uint32_t>(REDUCE_DST_ELEMS * 4));
    }

    __aicore__ inline void Process()
    {
        // 按 tileRows_ 行一批处理本核的行区间
        for (int64_t r = rowStart_; r < rowEnd_; r += tileRows_) {
            int64_t nRows = MinI(tileRows_, rowEnd_ - r);  // 最后一批可能不满
            int64_t gmOffset = r * L_;
            CopyIn(gmOffset, nRows);
            // 这里频繁使用 PipeBarrier<PIPE_ALL> 而不是细粒度的 PIPE_MTE2/PIPE_V，
            // 是为正确性保守起见（跨步搬运与向量计算可能交错在多个 buffer 上）。
            // 逐元素算子靠 TQue 的 EnQue/DeQue 自动插入同步，这里用 TBuf 只能手工加。
            PipeBarrier<PIPE_ALL>();
            Compute(nRows);
            PipeBarrier<PIPE_ALL>();
            CopyOut(gmOffset, nRows);
            PipeBarrier<PIPE_ALL>();
        }
    }

private:
    // 一次搬入 nRows 行（GM 中行连续，UB 中按 32B 对齐的行间距存放）
    /*
     * 与逐元素算子最大的差异在 DataCopyExtParams 的语义：
     *   blockCount = 行数，blockLen = 每行字节数，srcStride = 行间额外跳过的字节数。
     * 末轴路径里行在 GM 中是连续排布的，所以 srcStride = 0；
     * 而 UB 端每行用 LpadT_ 对齐存放，因为 LpadT_ 恰好等于“32B 对齐后的行宽”，
     * 连续排下去天然就是对齐的，所以 dstStride 也为 0。
     * 这条“offset 刚好等于对齐宽度”的巧合，是非末轴路径不成立的（见 CopyInSlab）。
     * 另外这里用 DataCopyPad 而非 DataCopy：当 L_ 不是对齐长度时，
     * 尾部多出的 padding 区域需要填充，DataCopyPad 才能安全处理。
     */
    __aicore__ inline void CopyIn(int64_t gmOffset, int64_t nRows)
    {
        DataCopyPadExtParams<T> padParams;
        padParams.isPad = false;
        if constexpr (sizeof(T) == 4) {
            // fp32：直接搬进计算 buffer，省一次 Cast
            LocalTensor<float> dst = f32Buf_.Get<float>();
            DataCopyExtParams cp;
            cp.blockCount = static_cast<uint16_t>(nRows);
            cp.blockLen = static_cast<uint32_t>(L_ * sizeof(T));
            cp.srcStride = 0;
            // UB 端每行按 32B 向上取整存放（本行恰为 Lpad 元素），故无额外块间隔
            cp.dstStride = 0;
            DataCopyPad(dst, xGm_[gmOffset], cp, padParams);
        } else {
            // fp16/bf16：先搬进 T buffer，Compute 里再 Cast 到 fp32
            LocalTensor<T> dst = inBuf_.Get<T>();
            DataCopyExtParams cp;
            cp.blockCount = static_cast<uint16_t>(nRows);
            cp.blockLen = static_cast<uint32_t>(L_ * sizeof(T));
            cp.srcStride = 0;
            cp.dstStride = 0;
            DataCopyPad(dst, xGm_[gmOffset], cp, padParams);
        }
    }

    /*
     * 逐行调用 SoftmaxRow。注意每行是独立的一整条归约：
     * 行与行之间没有数据依赖，但行内 max -> sum -> normalize 有严格顺序依赖，
     * 无法像 tanh 那样把整个 tile 丢给一条向量指令流水跑完。
     * 每行的入参 offF = rr * LpadF_ 而不是 rr * L_，这个差值就是 padding。
     */
    __aicore__ inline void Compute(int64_t nRows)
    {
        int32_t n = static_cast<int32_t>(L_);
        LocalTensor<float> f32 = f32Buf_.Get<float>();
        LocalTensor<float> tmp = tmpBuf_.Get<float>();
        LocalTensor<float> red = redBuf_.Get<float>();
        for (int64_t rr = 0; rr < nRows; ++rr) {
            int64_t offF = rr * LpadF_;
            if constexpr (sizeof(T) != 4) {
                // 只 Cast n 个元素，padding 区不参与计算（否则会把脏数据当成输入）
                LocalTensor<T> inT = inBuf_.Get<T>();
                Cast(f32[offF], inT[rr * LpadT_], RoundMode::CAST_NONE, static_cast<uint32_t>(n));
            }
            auto row = f32[offF];
            SoftmaxRow(row, n, tmp, red);
            if constexpr (sizeof(T) != 4) {
                // RoundMode::CAST_RINT 表示就近取整，是 CANN 默认的精度模式
                LocalTensor<T> outT = outBuf_.Get<T>();
                Cast(outT[rr * LpadT_], row, RoundMode::CAST_RINT, static_cast<uint32_t>(n));
            }
        }
    }

    __aicore__ inline void CopyOut(int64_t gmOffset, int64_t nRows)
    {
        if constexpr (sizeof(T) == 4) {
            LocalTensor<float> src = f32Buf_.Get<float>();
            DataCopyExtParams cp;
            cp.blockCount = static_cast<uint16_t>(nRows);
            cp.blockLen = static_cast<uint32_t>(L_ * 4);
            cp.srcStride = 0;
            cp.dstStride = 0;
            DataCopyPad(yGm_[gmOffset], src, cp);
        } else {
            LocalTensor<T> src = outBuf_.Get<T>();
            DataCopyExtParams cp;
            cp.blockCount = static_cast<uint16_t>(nRows);
            cp.blockLen = static_cast<uint32_t>(L_ * sizeof(T));
            cp.srcStride = 0;
            cp.dstStride = 0;
            DataCopyPad(yGm_[gmOffset], src, cp);
        }
    }

private:
    TPipe pipe_;
    TBuf<TPosition::VECCALC> inBuf_;
    TBuf<TPosition::VECCALC> outBuf_;
    TBuf<TPosition::VECCALC> f32Buf_;
    TBuf<TPosition::VECCALC> tmpBuf_;
    TBuf<TPosition::VECCALC> redBuf_;

    GlobalTensor<T> xGm_;
    GlobalTensor<T> yGm_;

    int64_t rowStart_ = 0;
    int64_t rowEnd_ = 0;
    int64_t L_ = 0;
    int64_t tileRows_ = 1;
    int64_t LpadT_ = 0;
    int64_t LpadF_ = 0;
};

// ---------------------------------------------------------------------------
// 非末轴 softmax（innerSize > 1）
// ---------------------------------------------------------------------------
/*
 * 这是 softmax 与逐元素算子差别最大的一条路径，也是最难写的部分。
 *
 * 问题本质：当 dim 不是最后一维时，要归约的那条轴在内存里不是连续的。
 * 例如 (2,3,4) 沿 dim=1 归约，元素 x[o][k][g] 与 x[o][k+1][g] 相隔 4 个元素。
 * 逐元素算子从不关心内存间隔；这里却必须按“跨步”访问，因此：
 *   - 搬运用 srcStride/dstStride 表达跨步（CopyInSlab）；
 *   - 无法一趟算完，要把输入读 3 遍：先求 max、再求 sum、最后归一化输出；
 *   - 为此牺牲流水与双缓冲，改用 TBuf 常驻 + PipeBarrier 保证三趟之间顺序。
 *
 * 并行切分也完全不同：末轴路径按“行”分核；这里按 (outer, innerTile) 组成的
 * 二维 tile 网格分核，每个 tile 内部还要沿 axisLen 再切块，形成三层循环。
 */
template <typename T>
class SoftmaxInner {
public:
    __aicore__ inline SoftmaxInner() {}

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, const SoftmaxTilingData* t)
    {
        // 本核负责的 tile 区间。tile 全局编号规则：tile = o * tilesInInner_ + gi
        // （即对每个 outer 行，再按 inner 方向切成 tilesInInner_ 份列条带）
        int64_t blockIdx = static_cast<int64_t>(GetBlockIdx());
        tileStart_ = t->tilesPerCore * blockIdx;
        tileEnd_ = MinI(tileStart_ + t->tilesPerCore, t->totalTiles);
        if (tileStart_ > t->totalTiles) {
            tileStart_ = t->totalTiles;
            tileEnd_ = t->totalTiles;
        }
        outer_ = t->numRows;
        L_ = t->axisLen;
        G_ = t->innerSize;
        tileAxis_ = t->tileAxis;
        tileInner_ = t->tileInner;
        padInner_ = t->padInner;
        tilesInInner_ = t->tilesInInner;

        xGm_.SetGlobalBuffer((__gm__ T*)x);
        yGm_.SetGlobalBuffer((__gm__ T*)y);

        if constexpr (sizeof(T) != 4) {
            pipe_.InitBuffer(inBuf_, static_cast<uint32_t>(tileAxis_ * padInner_ * sizeof(T)));
            pipe_.InitBuffer(outBuf_, static_cast<uint32_t>(tileAxis_ * padInner_ * sizeof(T)));
        }
        pipe_.InitBuffer(f32Buf_, static_cast<uint32_t>(tileAxis_ * padInner_ * 4));
        pipe_.InitBuffer(vecBuf_, static_cast<uint32_t>(5 * padInner_ * 4));
    }

    /*
     * 三层循环的结构（逐元素算子只有最内一层“按 tile 顺序处理”的循环）：
     *   第 1 层：本核负责的 tile（outer × innerTile 网格）—— 核间并行
     *   第 2 层：tile 内沿 axisLen 分块 k0 —— 控制单次搬入量不超 UB
     *   第 3 层：三趟遍历（ProcessTile 内）—— 求 max / 求 sum / 归一化
     */
    __aicore__ inline void Process()
    {
        for (int64_t tile = tileStart_; tile < tileEnd_; ++tile) {
            // 还原 tile 全局编号 -> (outer 行号 o, inner 方向的第 gi 个列条带)
            int64_t o = tile / tilesInInner_;
            int64_t gi = tile % tilesInInner_;
            int64_t g0 = gi * tileInner_;
            // lanes = 本条带实际列数；最后一个条带可能不足 tileInner
            int64_t lanes = MinI(tileInner_, G_ - g0);
            if (lanes <= 0) {
                continue;
            }
            // 列宽按 32B 对齐（对齐单位随 dtype 变化：fp32 是 8 元素）
            int64_t align = 32 / static_cast<int64_t>(sizeof(T));
            int64_t pad = AlignUpI(lanes, align);
            if (pad > padInner_) {
                pad = padInner_;
            }
            ProcessTile(o, g0, lanes, pad);
        }
    }

private:
    /*
     * 逻辑下标 (o, k0, g0) 换算成一维偏移：
     *   (o * L_ + k0) * G_ + g0
     * 也就是 [outer, axisLen, inner] 三维布局下，行主序定位到“第 o 行、
     * 第 k0 条轴、第 g0 列”的起点。逐元素算子的偏移只是 index * tileLength，
     * 没有这种多维换算。
     */
    __aicore__ inline int64_t GmOffset(int64_t o, int64_t k0, int64_t g0) const
    {
        return (o * L_ + k0) * G_ + g0;
    }

    /*
     * 搬入 [rows, lanes] 子块：GM 行间距 G_（字节），UB 行间距 pad（32B 块对齐）。
     * strided 2D 搬运单批 blockCount 限制在 32 行以内，避免硬件隐式上限丢行。
     *
     * 这是整个 softmax 里最“非逐元素”的代码，需要逐字段理解：
     *
     *   blockCount = nb      —— 本次搬 nb 行（一行 = 沿 axis 方向的一根“柱子”）
     *   blockLen   = lanes*sz—— 每行只取 lanes 个元素（一个 inner 条带，不是整行）
     *   srcStride  = (G_-lanes)*sz
     *                          —— GM 中“上一行末尾”到“下一行开头”要跳过的字节数。
     *                             因为 GM 里两根柱子之间隔着 G_ 个元素，只取 lanes 个，
     *                             所以要跳过 G_ - lanes 个。逐元素算子永远 srcStride=0。
     *   dstStride  = 0       —— UB 里按 pad 紧凑存放，行与行首尾相接无空隙。
     *
     * 注意 UB 端用的是 pad 而不是 lanes 作为行间距：DataCopyPad 会把每行写到
     * 32B 对齐的位置，所以这里 dstStride=0 且步进用 pad 是自洽的。
     *
     * 还有一处硬件陷阱：strided 2D 搬运单次 blockCount 最多 32 行，
     * 超过会静默丢行（不报错、结果少几行）。所以这里用 MAX_STRIDED_ROWS=32
     * 再套一层循环分批搬。逐元素算子的连续大块搬运不受此限制。
     */
    __aicore__ inline void CopyInSlab(int64_t gmOffset, int64_t rows, int64_t lanes, int64_t pad)
    {
        DataCopyPadExtParams<T> padParams;
        padParams.isPad = false;
        for (int64_t s = 0; s < rows; s += MAX_STRIDED_ROWS) {
            int64_t nb = MinI(MAX_STRIDED_ROWS, rows - s);
            int64_t off = gmOffset + s * G_;
            if constexpr (sizeof(T) == 4) {
                LocalTensor<float> dst = f32Buf_.Get<float>();
                DataCopyExtParams cp;
                cp.blockCount = static_cast<uint16_t>(nb);
                cp.blockLen = static_cast<uint32_t>(lanes * 4);
                cp.srcStride = static_cast<uint32_t>((G_ - lanes) * 4);
                cp.dstStride = 0;
                DataCopyPad(dst[s * pad], xGm_[off], cp, padParams);
            } else {
                LocalTensor<T> dst = inBuf_.Get<T>();
                DataCopyExtParams cp;
                cp.blockCount = static_cast<uint16_t>(nb);
                cp.blockLen = static_cast<uint32_t>(lanes * sizeof(T));
                cp.srcStride = static_cast<uint32_t>((G_ - lanes) * sizeof(T));
                cp.dstStride = 0;
                DataCopyPad(dst[s * pad], xGm_[off], cp, padParams);
            }
        }
    }

    /*
     * 回写的跨步方向与搬入恰好镜像：
     *   UB 里数据紧凑排布（srcStride=0）
     *   GM 里要按 G_ 的行间距散开写回（dstStride=(G_-lanes)*sz）
     * 也就是说搬入时“跨步在源”，搬出时“跨步在目的”，这是非末轴规约的典型模式。
     *
     * 注意 stride 的单位不对称（AscendC 的坑）：
     *   GM 侧（这里的 dstStride）单位是“字节”；
     *   UB 侧（CopyInSlab 的 dstStride / 这里的 srcStride）单位是“32B 块”。
     * 所以这里 (G_-lanes)*sz 要乘元素字节数，而 UB 侧即使有间隔也只填块数。
     */
    __aicore__ inline void CopyOutSlab(int64_t gmOffset, int64_t rows, int64_t lanes, int64_t pad)
    {
        for (int64_t s = 0; s < rows; s += MAX_STRIDED_ROWS) {
            int64_t nb = MinI(MAX_STRIDED_ROWS, rows - s);
            int64_t off = gmOffset + s * G_;
            if constexpr (sizeof(T) == 4) {
                LocalTensor<float> src = f32Buf_.Get<float>();
                DataCopyExtParams cp;
                cp.blockCount = static_cast<uint16_t>(nb);
                cp.blockLen = static_cast<uint32_t>(lanes * 4);
                cp.srcStride = 0;
                cp.dstStride = static_cast<uint32_t>((G_ - lanes) * 4);
                DataCopyPad(yGm_[off], src[s * pad], cp);
            } else {
                LocalTensor<T> src = outBuf_.Get<T>();
                DataCopyExtParams cp;
                cp.blockCount = static_cast<uint16_t>(nb);
                cp.blockLen = static_cast<uint32_t>(lanes * sizeof(T));
                cp.srcStride = 0;
                cp.dstStride = static_cast<uint32_t>((G_ - lanes) * sizeof(T));
                DataCopyPad(yGm_[off], src[s * pad], cp);
            }
        }
    }

    // 把本 chunk 的 T 数据转换成 float32 并按行间距 pad 排布
    // 注意 Cast 的长度用 pad 而不是 lanes：padding 区也要初始化成有效值，
    // 否则第一趟 Max / 第二趟 Add 会把未初始化的脏数据累加进去（结果可能变 NaN）。
    __aicore__ inline void CastSlab(int64_t rows, int64_t pad)
    {
        if constexpr (sizeof(T) != 4) {
            LocalTensor<T> inT = inBuf_.Get<T>();
            LocalTensor<float> f32 = f32Buf_.Get<float>();
            for (int64_t rr = 0; rr < rows; ++rr) {
                Cast(f32[rr * pad], inT[rr * pad], RoundMode::CAST_NONE, static_cast<uint32_t>(pad));
            }
        }
    }

    /*
     * ProcessTile：单个 tile 的完整三趟流程。对照 tanh.h 的 Compute()：
     *   tanh:  CopyIn 一次 -> 一串逐元素指令 -> CopyOut 一次      （1 趟）
     *   here:  3 次完整 CopyIn + 计算 -> 每块 CopyOut              （3 趟）
     *
     * 之所以是 3 趟，是因为 axis 方向的数据不可能全部驻留 UB：
     *   第 1 趟 只求 max         （需要读完所有 axis 元素）
     *   第 2 趟 求 sum(exp(x-max))（依赖第 1 趟的 max）
     *   第 3 趟 归一化并输出      （依赖第 2 趟的 sum）
     * 每趟都重新从 GM 搬数据，用带宽换 UB 空间。这是规约算子在 axisLen 很大时的
     * 标准解法；逐元素算子不存在这种“必须反复读写同一数据”的需求。
     */
    __aicore__ inline void ProcessTile(int64_t o, int64_t g0, int64_t lanes, int64_t pad)
    {
        int32_t pl = static_cast<int32_t>(pad);
        LocalTensor<float> vec = vecBuf_.Get<float>();
        // vecBuf_ 手工切成 5 段，每段 pad 个 float（5*padInner 已在 tiling 中预留）：
        //   accMax / accSum / invSum / tmpRow / ones
        // 这是规约算子典型的“多个同形状向量累加器”布局；
        // 逐元素算子只需 xLocal/yLocal 一进一出，没有这些累加器。
        LocalTensor<float> accMax = vec[0];
        LocalTensor<float> accSum = vec[pad];
        LocalTensor<float> invSum = vec[2 * pad];
        LocalTensor<float> tmpRow = vec[3 * pad];
        LocalTensor<float> ones = vec[4 * pad];
        LocalTensor<float> f32 = f32Buf_.Get<float>();

        // 累加器初始化为“负的最大浮点”而非 0：
        // max 的初值必须是元素下界（-FLT_MAX 等价于 -inf 但安全），sum 的初值是 0。
        Duplicate(accMax, NUM_NEG_INF, pl);
        Duplicate(accSum, 0.0f, pl);

        // 第一趟：求 axis 方向最大值
        // 注意这里是“整条柱子累加到 accMax”，对每个 inner 列独立归约——
        // 相当于 pad 个并行的一维归约。逐元素算子没有这种“按列并行归约”。
        for (int64_t k0 = 0; k0 < L_; k0 += tileAxis_) {
            int64_t rows = MinI(tileAxis_, L_ - k0);
            CopyInSlab(GmOffset(o, k0, g0), rows, lanes, pad);
            PipeBarrier<PIPE_ALL>();
            CastSlab(rows, pad);
            for (int64_t rr = 0; rr < rows; ++rr) {
                Max(accMax, accMax, f32[rr * pad], pl);
            }
            PipeBarrier<PIPE_ALL>();
        }

        // 第二趟：sum(exp(x - max))
        // 这里只算 sum 不写回，所以最后还要第三趟重新算一遍 exp。
        // 这是一种“多算一遍、少存一份”的取舍：若把 exp 结果存回 UB，
        // 大 axisLen 下 UB 放不下。逐元素算子无需做这种取舍。
        for (int64_t k0 = 0; k0 < L_; k0 += tileAxis_) {
            int64_t rows = MinI(tileAxis_, L_ - k0);
            CopyInSlab(GmOffset(o, k0, g0), rows, lanes, pad);
            PipeBarrier<PIPE_ALL>();
            CastSlab(rows, pad);
            for (int64_t rr = 0; rr < rows; ++rr) {
                Sub(tmpRow, f32[rr * pad], accMax, pl);
                Exp(tmpRow, tmpRow, pl);
                Add(accSum, accSum, tmpRow, pl);
            }
            PipeBarrier<PIPE_ALL>();
        }
        // 逐元素取倒数：用 Div(1, sum) 保证 fp32 精度（Reciprocal 为低精度近似）
        // 注意 accSum 在求和过程中可能为 0（比如某列全是 -inf），此处未特判，
        // 依赖输入范围保证 sum > 0。
        Duplicate(ones, 1.0f, pl);
        Div(invSum, ones, accSum, pl);

        // 第三趟：归一化输出
        // 每搬入一个 axis 块就立刻算完、转回 T、写回，所以输出只占 UB 一份 tileAxis 块，
        // 而不是整个 [axisLen, lanes]。这和逐元素算子“搬一块算一块”的思路一致，
        // 但这里的“一块”是 axis 方向的一个切片，且要乘上第 2 趟的 invSum。
        for (int64_t k0 = 0; k0 < L_; k0 += tileAxis_) {
            int64_t rows = MinI(tileAxis_, L_ - k0);
            CopyInSlab(GmOffset(o, k0, g0), rows, lanes, pad);
            PipeBarrier<PIPE_ALL>();
            CastSlab(rows, pad);
            for (int64_t rr = 0; rr < rows; ++rr) {
                Sub(tmpRow, f32[rr * pad], accMax, pl);
                Exp(tmpRow, tmpRow, pl);
                Mul(f32[rr * pad], tmpRow, invSum, pl);
                if constexpr (sizeof(T) != 4) {
                    LocalTensor<T> outT = outBuf_.Get<T>();
                    Cast(outT[rr * pad], f32[rr * pad], RoundMode::CAST_RINT, static_cast<uint32_t>(pl));
                }
            }
            PipeBarrier<PIPE_ALL>();
            CopyOutSlab(GmOffset(o, k0, g0), rows, lanes, pad);
            PipeBarrier<PIPE_ALL>();
        }
    }

private:
    TPipe pipe_;
    TBuf<TPosition::VECCALC> inBuf_;
    TBuf<TPosition::VECCALC> outBuf_;
    TBuf<TPosition::VECCALC> f32Buf_;
    TBuf<TPosition::VECCALC> vecBuf_;

    GlobalTensor<T> xGm_;
    GlobalTensor<T> yGm_;

    int64_t tileStart_ = 0;
    int64_t tileEnd_ = 0;
    int64_t outer_ = 1;
    int64_t L_ = 1;
    int64_t G_ = 1;
    int64_t tileAxis_ = 1;
    int64_t tileInner_ = 1;
    int64_t padInner_ = 1;
    int64_t tilesInInner_ = 1;
};

// ---------------------------------------------------------------------------
// 统一入口：按 innerSize 选择路径
// ---------------------------------------------------------------------------
/*
 * 两条路径的存在本身就是“规约算子 vs 逐元素算子”的差别：
 * 逐元素算子的核函数没有分支，tileLength 一样大，一条 Compute 走天下；
 * softmax 必须根据 dim 的位置分裂成两套完全不同的数据组织方式。
 */
template <typename T>
class SoftmaxKernel {
public:
    /*
     * 运行期按 innerSize 分流，只 Init 实际使用的那条路径。
     * 这里没用 if constexpr 而用普通 if：innerSize 来自 tiling 数据，是运行期值，
     * 不是模板参数，编译器无法在编译期消除分支——代价是两条路径的代码都会
     * 打进同一个 kernel 二进制（这是 dim 进不了 tiling key 的必然结果）。
     */
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, const SoftmaxTilingData* t)
    {
        if (t->innerSize == 1) {
            lastDim_.Init(x, y, t);
        } else {
            inner_.Init(x, y, t);
        }
        isLastDim_ = (t->innerSize == 1);
    }

    __aicore__ inline void Process()
    {
        if (isLastDim_) {
            lastDim_.Process();
        } else {
            inner_.Process();
        }
    }

private:
    SoftmaxLastDim<T> lastDim_;
    SoftmaxInner<T> inner_;
    bool isLastDim_ = true;
};

} // namespace NsSoftmax
#endif // SOFTMAX_H