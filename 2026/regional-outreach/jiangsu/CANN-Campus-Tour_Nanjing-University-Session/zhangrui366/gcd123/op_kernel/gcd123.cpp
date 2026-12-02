/**
 * @file gcd123.cpp
 * @brief Gcd123 算子 AscendC Kernel 侧实现。
 *
 *   输入 self、other：float16、ND、4 维 [N4, N3, N2, N1]，满足 broadcast 关系；
 *   输出 out        ：float16、ND，shape = broadcast(self, other)。
 *
 *     out[i] = gcd(round(|self[i]|), round(|other[i]|))
 *     gcd(a, 0) = gcd(0, a) = a ；gcd(0, 0) = 0
 *
 *   round 为"四舍五入到最近整数（.5 远离零）"。取整在 Kernel 内完成，
 *   算子语义自洽，不依赖调用方的数据预处理。
 *
 * ===========================================================================
 * 一、Broadcast 处理
 * ===========================================================================
 * Host 侧把两个输入各维的"有效 stride"算好并随 tiling 下发：被广播的维 stride = 0，
 * 其余为该输入的连续 stride。于是对输出坐标 (i4, i3, i2, i1)：
 *
 *     inOffset = i4*s4 + i3*s3 + i2*s2 + i1*s1
 *
 * 广播维自动折叠为 0，Kernel 内不需要任何"该维是否为 1"的分支。
 *
 * 输出视为 [outer, N1] 的二维矩阵，核内按"行块（tile）"推进：
 *   (a) 最内维不广播：逐行（或整段）DataCopy 搬入，源地址与行首 32 元素对齐；
 *   (b) 最内维被广播（selfN1 == 1）：每行只取 1 个标量，用 Duplicate 在 UB 内摊开，
 *       避免 DataCopy 源地址非对齐的问题；GetValue 次数为 O(rows)，与 N1 无关。
 *
 * 首行行内偏移 i1 恒满足 i1 % 32 == 0：每核起点按 32 元素对齐，且核内 tile 的
 * 元素数 tileElems 必为 32 的整数倍（tileRows = 2048 / N1，N1 <= 2048）。
 *
 * ===========================================================================
 * 二、GCD 算法
 * ===========================================================================
 * float16 尾数仅 11 位，不足以承载迭代中间量，故中间计算全部提升到 float32：
 *   half -> float32 -> Round(四舍五入) -> Abs  =>  精确的非负整数
 * 迭代结束后 Cast 回 half。
 *
 * 全向量、无数据相关分支的迭代过程：
 *   1) b < 1 的元素（即 b == 0）结果就是 a：把 b 置为 1，则 r 恒为 0、a 不再变化，
 *      结果自然正确，同时避免除零；
 *   2) 每轮：q = int(a/b)（向零截断），r = a - q*b，再把 r 归位到 [0, b)；
 *   3) (a, b) <- (b, r)，但只对"活跃"元素（b > 1）替换，已收敛元素保持不动；
 *   4) 全局 max(a,b) <= 1 时所有结果必为 1，可提前退出。
 *
 * 浮点取余迭代次数上界约 4.785*log10(max)+1.67（max = 65504 时约 25 轮），
 * 因此 maxIter 取 60 轮，并配合上面的提前退出，通常 8~25 轮即收敛。
 *
 * ===========================================================================
 * 三、UB 预算（S = tileElems <= 2048）
 * ===========================================================================
 *   输入队列：3 个 half 队列（self/other/out）× 2 缓冲 × 2B = 12 B/元素
 *   中间缓冲：a、b、q、r、m、n 共 6 个 float 缓冲              = 24 B/元素
 *   掩码    ：cmp(uint8) 1 个                                 =  1 B/元素
 *   合计 37 B/元素 × 2048 ≈ 74KB，远小于 192KB/256KB 的 UB 容量。
 *
 * ===========================================================================
 * 四、并行策略
 * ===========================================================================
 * 每核负责 rowsPerCore 行（32 元素对齐，避免跨核写同一 64B DataCache 行），
 * 核内再切 tile，按 CopyIn -> Compute -> CopyOut 流水，队列双缓冲。
 */
#include "kernel_operator.h"

#include "../../op_host/gcd123_tiling.h"

using namespace AscendC;

namespace {

constexpr int32_t kBufNum = 2;       // 队列缓冲深度（双缓冲流水）
constexpr uint32_t kAlignElems = 32; // 32 个 float16 = 64B = 一行 DataCache（与 Host 侧对齐粒度一致）
constexpr float kZero = 0.0f;
constexpr float kOne = 1.0f;

class KernelGcd123 {
public:
    __aicore__ inline KernelGcd123() {}

    __aicore__ inline void Init(GM_ADDR self, GM_ADDR other, GM_ADDR out,
                                const optiling::Gcd123TilingData *tiling)
    {
        // -------------------- 解析 tiling --------------------
        rowsPerCore_ = tiling->rowsPerCore;
        n4_ = tiling->outN4;
        n3_ = tiling->outN3;
        n2_ = tiling->outN2;
        n1_ = tiling->outN1;
        outer_ = tiling->outOuter;
        selfStride_[0] = tiling->selfS4;
        selfStride_[1] = tiling->selfS3;
        selfStride_[2] = tiling->selfS2;
        selfStride_[3] = tiling->selfS1;
        otherStride_[0] = tiling->otherS4;
        otherStride_[1] = tiling->otherS3;
        otherStride_[2] = tiling->otherS2;
        otherStride_[3] = tiling->otherS1;
        selfN1_ = tiling->selfN1;
        otherN1_ = tiling->otherN1;
        tileRows_ = tiling->tileRows;
        tileElems_ = tiling->tileElems;
        maxIter_ = tiling->maxIter;

        // -------------------- 本核负责的行区间 [rowBegin_, rowEnd_) --------------------
        const uint32_t blockIdx = static_cast<uint32_t>(GetBlockIdx());
        const uint32_t blockNum = static_cast<uint32_t>(GetBlockNum());
        if (blockIdx < blockNum) {
            rowBegin_ = blockIdx * rowsPerCore_;
            if (rowBegin_ > outer_) {
                rowBegin_ = outer_;
            }
            if (blockIdx == blockNum - 1U) {
                rowEnd_ = outer_; // 末核负责所有剩余行
            } else {
                rowEnd_ = (rowBegin_ + rowsPerCore_ < outer_) ? (rowBegin_ + rowsPerCore_) : outer_;
            }
            if (rowEnd_ < rowBegin_) {
                rowEnd_ = rowBegin_;
            }
        }

        selfGm_.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(self));
        otherGm_.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(other));
        outGm_.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(out));

        if (tileElems_ == 0U) {
            return;
        }

        // -------------------- UB 分配 --------------------
        pipe_.InitBuffer(inSelfQue_, kBufNum, tileElems_ * sizeof(half));
        pipe_.InitBuffer(inOtherQue_, kBufNum, tileElems_ * sizeof(half));
        pipe_.InitBuffer(outQue_, kBufNum, tileElems_ * sizeof(half));

        pipe_.InitBuffer(aBuf_, tileElems_ * sizeof(float));     // 约数 a
        pipe_.InitBuffer(bBuf_, tileElems_ * sizeof(float));     // 约数 b
        pipe_.InitBuffer(qBuf_, tileElems_ * sizeof(float));     // 商 q
        pipe_.InitBuffer(rBuf_, tileElems_ * sizeof(float));     // 余 r
        pipe_.InitBuffer(mBuf_, tileElems_ * sizeof(float));     // 中间量
        pipe_.InitBuffer(nBuf_, tileElems_ * sizeof(float));     // 中间量
        pipe_.InitBuffer(cmpBuf_, tileElems_ * sizeof(uint8_t)); // 比较掩码
    }

    __aicore__ inline void Process()
    {
        if (rowBegin_ >= rowEnd_ || tileElems_ == 0U || tileRows_ == 0U || n1_ == 0U) {
            return;
        }
        const uint32_t rowsThisCore = rowEnd_ - rowBegin_;
        for (uint32_t done = 0; done < rowsThisCore; done += tileRows_) {
            uint32_t rows = rowsThisCore - done;
            if (rows > tileRows_) {
                rows = tileRows_;
            }
            const uint32_t elems = rows * n1_;
            const uint32_t rowBase = rowBegin_ + done;

            CopyIn(rowBase, rows);
            Compute(elems);
            CopyOut(rowBase, elems);
        }
    }

private:
    // ==================================================================
    // 坐标换算
    // ==================================================================

    // 行号 -> (i4, i3, i2)
    __aicore__ inline void RowToCoord(uint32_t row, uint32_t &i4, uint32_t &i3, uint32_t &i2) const
    {
        const uint64_t n32 = static_cast<uint64_t>(n3_) * n2_;
        if (n32 == 0U) {
            i4 = 0U;
            i3 = 0U;
            i2 = 0U;
            return;
        }
        i4 = static_cast<uint32_t>(row / n32);
        const uint32_t rem = static_cast<uint32_t>(row % n32);
        i3 = (n2_ == 0U) ? 0U : rem / n2_;
        i2 = (n2_ == 0U) ? 0U : rem % n2_;
    }

    // 行首（i1 = 0）在输入中的线性偏移；广播维 stride = 0 不贡献偏移
    __aicore__ inline uint32_t RowOffset(const uint32_t stride[4], uint32_t i4, uint32_t i3,
                                         uint32_t i2) const
    {
        return i4 * stride[0] + i3 * stride[1] + i2 * stride[2];
    }

    // ==================================================================
    // 流水三段
    // ==================================================================

    __aicore__ inline void CopyIn(uint32_t rowBase, uint32_t rows)
    {
        LocalTensor<half> selfLocal = inSelfQue_.AllocTensor<half>();
        LocalTensor<half> otherLocal = inOtherQue_.AllocTensor<half>();

        LoadTile(selfGm_, selfLocal, selfStride_, selfN1_, rowBase, rows);
        LoadTile(otherGm_, otherLocal, otherStride_, otherN1_, rowBase, rows);

        inSelfQue_.EnQue(selfLocal);
        inOtherQue_.EnQue(otherLocal);
    }

    /**
     * 把一个 tile 的输入按 broadcast 关系搬入 UB。
     */
    __aicore__ inline void LoadTile(const GlobalTensor<half> &gm, const LocalTensor<half> &dst,
                                    const uint32_t stride[4], uint32_t inN1, uint32_t rowBase,
                                    uint32_t rows)
    {
        if (inN1 == n1_) {
            // ---- (a) 最内维不广播：逐行搬运 ----
            uint32_t i4 = 0;
            uint32_t i3 = 0;
            uint32_t i2 = 0;
            RowToCoord(rowBase, i4, i3, i2);
            const uint32_t base = RowOffset(stride, i4, i3, i2);

            // dim2 未广播、且本次行数不跨越 n2 边界时，源/目的地址均连续，一次搬完
            if (stride[2] == n1_ && n2_ > 0U && i2 < n2_ && rows <= (n2_ - i2)) {
                DataCopy(dst, gm[base], rows * n1_);
                return;
            }
            DataCopy(dst, gm[base], n1_);
            for (uint32_t k = 1; k < rows; ++k) {
                uint32_t k4 = 0;
                uint32_t k3 = 0;
                uint32_t k2 = 0;
                RowToCoord(rowBase + k, k4, k3, k2);
                DataCopy(dst[k * n1_], gm[RowOffset(stride, k4, k3, k2)], n1_);
            }
            return;
        }

        // ---- (b) 最内维被广播：每行取 1 个标量后摊开 ----
        for (uint32_t k = 0; k < rows; ++k) {
            uint32_t k4 = 0;
            uint32_t k3 = 0;
            uint32_t k2 = 0;
            RowToCoord(rowBase + k, k4, k3, k2);
            const half v = gm.GetValue(RowOffset(stride, k4, k3, k2));
            Duplicate(dst[k * n1_], v, static_cast<int32_t>(n1_));
        }
    }

    __aicore__ inline void Compute(uint32_t elems)
    {
        LocalTensor<half> selfLocal = inSelfQue_.DeQue<half>();
        LocalTensor<half> otherLocal = inOtherQue_.DeQue<half>();
        LocalTensor<half> outLocal = outQue_.AllocTensor<half>();

        LocalTensor<float> a = aBuf_.Get<float>();
        LocalTensor<float> b = bBuf_.Get<float>();
        const int32_t cnt = static_cast<int32_t>(elems);

        // half -> float32 -> 四舍五入 -> 绝对值：得到精确的非负整数
        Cast(a, selfLocal, RoundMode::CAST_NONE, cnt);
        Round(a, a, cnt);
        Abs(a, a, cnt);
        Cast(b, otherLocal, RoundMode::CAST_NONE, cnt);
        Round(b, b, cnt);
        Abs(b, b, cnt);

        VectorGcd(a, b, cnt);

        // 结果 Cast 回 half（值域 [0, 65504]，half 可精确表示）
        Cast(outLocal, a, RoundMode::CAST_NONE, cnt);

        outQue_.EnQue<half>(outLocal);
        inSelfQue_.FreeTensor(selfLocal);
        inOtherQue_.FreeTensor(otherLocal);
    }

    __aicore__ inline void CopyOut(uint32_t rowBase, uint32_t elems)
    {
        LocalTensor<half> outLocal = outQue_.DeQue<half>();
        DataCopy(outGm_[rowBase * n1_], outLocal, elems);
        outQue_.FreeTensor(outLocal);
    }

    // ==================================================================
    // 向量 GCD（原地：结果写回 a）
    // ==================================================================
    /**
     * @param a    被约数（float32，已取整并取绝对值）；返回时存放 gcd
     * @param b    约数（float32，已取整并取绝对值）
     * @param cnt  真实元素数
     */
    __aicore__ inline void VectorGcd(const LocalTensor<float> &a, const LocalTensor<float> &b, int32_t cnt)
    {
        LocalTensor<float> q = qBuf_.Get<float>();
        LocalTensor<float> r = rBuf_.Get<float>();
        LocalTensor<float> m = mBuf_.Get<float>();
        LocalTensor<float> nn = nBuf_.Get<float>(); // 每轮的除零保护缓冲 safeB
        LocalTensor<uint8_t> cmp = cmpBuf_.Get<uint8_t>();

        for (uint32_t iter = 0; iter < maxIter_; ++iter) {
            // ---- 1) 收敛判定：max(b) == 0 时所有元素都已完成，提前退出 ----
            //      归约结果落在首元素，标量单元读取前需 V -> S 同步。
            ReduceMax<float>(m, b, cnt, false);
            const event_t vToS = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_S));
            SetFlag<HardEvent::V_S>(vToS);
            WaitFlag<HardEvent::V_S>(vToS);
            if (m.GetValue(0) <= kZero) {
                break;
            }

            // ---- 2) 除零保护：Div 对 b == 0 的元素仍会执行，把该轮除数抬到 1 ----
            //      注意不能写回 b —— b == 0 表示"该元素已结束"，写回 1 会算错 gcd。
            Duplicate(nn, kOne, cnt);
            Max(nn, nn, b, cnt); // nn = max(1, b)

            // ---- 3) q = int(a / nn)，r = a - q * nn（向零截断，保证 q*nn <= a）----
            Div(q, a, nn, cnt);
            Cast(q, q, RoundMode::CAST_TRUNC, cnt);
            Mul(r, q, nn, cnt);
            Sub(r, a, r, cnt);

            // ---- 4) 把 r 归位到 [0, nn)：r < 0 -> r + nn；r >= nn -> r - nn ----
            Duplicate(m, kZero, cnt);
            Compare(cmp, r, m, CMPMODE::LT, cnt);
            Add(m, r, nn, cnt);
            Select(r, cmp, m, r, SELMODE::VSEL_TENSOR_TENSOR_MODE, cnt);

            Compare(cmp, r, nn, CMPMODE::GE, cnt);
            Sub(m, r, nn, cnt);
            Select(r, cmp, m, r, SELMODE::VSEL_TENSOR_TENSOR_MODE, cnt);

            // ---- 5) 仅对活跃元素（b > 0）做 (a, b) <- (b, r) ----
            //      b == 0 的元素结果已等于 a，必须冻结：
            //        gcd(a, 0) = a  <=>  冻结在该元素当前的 a 上。
            Duplicate(m, kZero, cnt);
            Compare(cmp, b, m, CMPMODE::GT, cnt);
            // a = mask ? b : a
            Select(m, cmp, b, a, SELMODE::VSEL_TENSOR_TENSOR_MODE, cnt);  // m = new_a
            Sub(q, a, m, cnt);                                            // q = a - new_a
            Sub(a, a, q, cnt);                                            // a = new_a
            // b = mask ? r : b
            Select(q, cmp, r, b, SELMODE::VSEL_TENSOR_TENSOR_MODE, cnt);  // q = new_b
            Sub(m, b, q, cnt);                                            // m = b - new_b
            Sub(b, b, m, cnt);                                            // b = new_b
        }
    }

private:
    TPipe pipe_;

    TQue<TPosition::VECIN, kBufNum> inSelfQue_;
    TQue<TPosition::VECIN, kBufNum> inOtherQue_;
    TQue<TPosition::VECOUT, kBufNum> outQue_;

    TBuf<TPosition::VECCALC> aBuf_;
    TBuf<TPosition::VECCALC> bBuf_;
    TBuf<TPosition::VECCALC> qBuf_;
    TBuf<TPosition::VECCALC> rBuf_;
    TBuf<TPosition::VECCALC> mBuf_;
    TBuf<TPosition::VECCALC> nBuf_;
    TBuf<TPosition::VECCALC> cmpBuf_;

    GlobalTensor<half> selfGm_;
    GlobalTensor<half> otherGm_;
    GlobalTensor<half> outGm_;

    // ---- tiling 参数 ----
    uint32_t rowsPerCore_ = 1;
    uint32_t n4_ = 1;
    uint32_t n3_ = 1;
    uint32_t n2_ = 1;
    uint32_t n1_ = 1;
    uint32_t outer_ = 1;
    uint32_t selfStride_[4] = {0, 0, 0, 0};
    uint32_t otherStride_[4] = {0, 0, 0, 0};
    uint32_t selfN1_ = 1;
    uint32_t otherN1_ = 1;
    uint32_t tileRows_ = 1;
    uint32_t tileElems_ = 1;
    uint32_t maxIter_ = 60;

    // ---- 本核负责的行区间 ----
    uint32_t rowBegin_ = 0;
    uint32_t rowEnd_ = 0;
};

} // namespace

/**
 * 核函数入口。形参顺序由算子工程约定：输入、输出、workspace、tiling。
 * 本算子不申请 workspace，第 4 个参数仅占位。
 */
extern "C" __global__ __aicore__ void gcd123(GM_ADDR self, GM_ADDR other, GM_ADDR out,
                                             GM_ADDR workspace, GM_ADDR tiling)
{
    (void)workspace;
    GET_TILING_DATA(tilingData, tiling);
    KernelGcd123 op;
    op.Init(self, other, out, &tilingData);
    op.Process();
}

// 直调（Kernel Launch）场景的启动函数
#ifndef ASCENDC_CPU_DEBUG
void gcd123_do(uint32_t blockDim, void *l2ctrl, void *stream, uint8_t *self, uint8_t *other,
               uint8_t *out, uint8_t *workspace, uint8_t *tiling)
{
    gcd123<<<blockDim, l2ctrl, stream>>>(self, other, out, workspace, tiling);
}
#endif
