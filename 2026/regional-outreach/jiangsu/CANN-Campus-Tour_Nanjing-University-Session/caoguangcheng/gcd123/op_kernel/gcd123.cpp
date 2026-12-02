/**
 * gcd123 算子 Kernel 侧实现（AscendC，AI Vector Core）
 *
 * 功能：out = gcd(self, other)，按元素求最大公约数。
 * 输入 self / other 为 float16（ND，4 维 [N4, N3, N2, N1]），二者满足 Broadcast 关系；
 * 输出 out 为二者 Broadcast 后的 Shape。
 *
 * 实现思路：
 *  - Tiling 将输出按“行”（最后一维 n1 个元素为单位）划分到各 Vector Core；
 *  - 每个核逐行处理：用 DataCopyPad 搬入 self 行与 other 行（维度为 1 时只搬
 *    1 个元素，行内其余位置复用该元素，即广播语义）；
 *  - 对行内每个元素将 float16 取整为 int32，用欧几里得辗转相除法求 GCD，
 *    结果再写回 float16 并搬出。
 */
#include "kernel_operator.h"

namespace AscendC {

namespace {

// 与 op_host/gcd123_tiling.h 中字段顺序保持一致（RawTilingData 按声明顺序打包）
struct Gcd123TilingLayout {
    uint32_t blockDim;
    uint32_t totalNum;
    uint32_t rows;
    uint32_t n4;
    uint32_t n3;
    uint32_t n2;
    uint32_t n1;
    uint32_t selfN4;
    uint32_t selfN3;
    uint32_t selfN2;
    uint32_t selfN1;
    uint32_t otherN4;
    uint32_t otherN3;
    uint32_t otherN2;
    uint32_t otherN1;
    uint64_t selfStride4;
    uint64_t selfStride3;
    uint64_t selfStride2;
    uint64_t otherStride4;
    uint64_t otherStride3;
    uint64_t otherStride2;
};

// 非负整数最大公约数：欧几里得辗转相除法
__aicore__ inline int32_t GcdInt(int32_t a, int32_t b)
{
    while (b != 0) {
        int32_t t = a % b;
        a = b;
        b = t;
    }
    return a;
}

} // namespace

class KernelGcd123 {
public:
    __aicore__ inline KernelGcd123() {}

    __aicore__ inline void Init(GM_ADDR self, GM_ADDR other, GM_ADDR out, GM_ADDR tiling)
    {
        // 解析 tiling（字段顺序见 Gcd123TilingLayout）
        __gm__ uint8_t *src = tiling;
        Gcd123TilingLayout t;
        uint32_t *u32Ptr = reinterpret_cast<uint32_t *>(&t);
        for (uint32_t i = 0; i < sizeof(Gcd123TilingLayout) / sizeof(uint32_t); ++i) {
            u32Ptr[i] = *reinterpret_cast<__gm__ uint32_t *>(src + i * sizeof(uint32_t));
        }

        blockDim_ = t.blockDim;
        rows_ = t.rows;
        n4_ = t.n4;
        n3_ = t.n3;
        n2_ = t.n2;
        n1_ = t.n1;
        selfN1_ = t.selfN1;
        otherN1_ = t.otherN1;
        selfStride4_ = t.selfStride4;
        selfStride3_ = t.selfStride3;
        selfStride2_ = t.selfStride2;
        otherStride4_ = t.otherStride4;
        otherStride3_ = t.otherStride3;
        otherStride2_ = t.otherStride2;

        selfGM_.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(self));
        otherGM_.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(other));
        outGM_.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(out));

        // 每行 n1 个 half，UB 缓冲区按 32B 对齐
        rowBytes_ = n1_ * sizeof(half);
        bufElems_ = (rowBytes_ + 31) / 32 * 32 / sizeof(half);

        pipe_.InitBuffer(inQueueSelf_, BUFFER_NUM, bufElems_ * sizeof(half));
        pipe_.InitBuffer(inQueueOther_, BUFFER_NUM, bufElems_ * sizeof(half));
        pipe_.InitBuffer(outQueue_, BUFFER_NUM, bufElems_ * sizeof(half));
    }

    __aicore__ inline void Process()
    {
        for (uint32_t row = GetBlockIdx(); row < rows_; row += blockDim_) {
            ProcessRow(row);
        }
    }

private:
    __aicore__ inline void ProcessRow(uint32_t row)
    {
        // 行号 -> [r4, r3, r2]
        const uint32_t r2 = row % n2_;
        uint32_t tmp = row / n2_;
        const uint32_t r3 = tmp % n3_;
        tmp /= n3_;
        const uint32_t r4 = tmp;

        const uint64_t selfOffset = r4 * selfStride4_ + r3 * selfStride3_ + r2 * selfStride2_;
        const uint64_t otherOffset = r4 * otherStride4_ + r3 * otherStride3_ + r2 * otherStride2_;

        CopyIn(selfGM_[selfOffset], selfN1_, inQueueSelf_);
        CopyIn(otherGM_[otherOffset], otherN1_, inQueueOther_);

        LocalTensor<half> selfLocal = inQueueSelf_.DeQue<half>();
        LocalTensor<half> otherLocal = inQueueOther_.DeQue<half>();
        LocalTensor<half> outLocal = outQueue_.AllocTensor<half>();

        for (uint32_t j = 0; j < n1_; ++j) {
            const uint32_t selfIdx = (selfN1_ == 1) ? 0 : j;
            const uint32_t otherIdx = (otherN1_ == 1) ? 0 : j;
            // float16 中保存的是非负整数，取整为 int32 后求 GCD
            const int32_t a = static_cast<int32_t>(selfLocal.GetValue(selfIdx));
            const int32_t b = static_cast<int32_t>(otherLocal.GetValue(otherIdx));
            outLocal.SetValue(j, static_cast<half>(GcdInt(a, b)));
        }

        outQueue_.EnQue<half>(outLocal);
        inQueueSelf_.FreeTensor(selfLocal);
        inQueueOther_.FreeTensor(otherLocal);

        // 搬出该行结果
        LocalTensor<half> outToStore = outQueue_.DeQue<half>();
        DataCopyExtParams outParams;
        outParams.blockLen = rowBytes_;
        outParams.srcStride = 0;
        outParams.dstStride = 0;
        DataCopyPad(outGM_[static_cast<uint64_t>(row) * n1_], outToStore, outParams);
        outQueue_.FreeTensor(outToStore);
    }

    // 搬入一行：行内元素个数为 rowLen（广播时为 1，行内其余位置由 GetValue 复用第 0 个元素）
    __aicore__ inline void CopyIn(GlobalTensor<half> &gm, uint32_t rowLen, TQue<QuePosition::VECIN, BUFFER_NUM> &queue)
    {
        LocalTensor<half> local = queue.AllocTensor<half>();
        DataCopyExtParams params;
        params.blockLen = rowLen * sizeof(half);
        params.srcStride = 0;
        params.dstStride = 0;
        DataCopyPad(local, gm, params);
        queue.EnQue<half>(local);
    }

    static constexpr uint32_t BUFFER_NUM = 2;

    TPipe pipe_;
    GlobalTensor<half> selfGM_;
    GlobalTensor<half> otherGM_;
    GlobalTensor<half> outGM_;
    TQue<QuePosition::VECIN, BUFFER_NUM> inQueueSelf_;
    TQue<QuePosition::VECIN, BUFFER_NUM> inQueueOther_;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outQueue_;

    uint32_t blockDim_ = 1;
    uint32_t rows_ = 0;
    uint32_t n4_ = 1;
    uint32_t n3_ = 1;
    uint32_t n2_ = 1;
    uint32_t n1_ = 1;
    uint32_t selfN1_ = 1;
    uint32_t otherN1_ = 1;
    uint64_t selfStride4_ = 0;
    uint64_t selfStride3_ = 0;
    uint64_t selfStride2_ = 0;
    uint64_t otherStride4_ = 0;
    uint64_t otherStride3_ = 0;
    uint64_t otherStride2_ = 0;
    uint32_t rowBytes_ = 0;
    uint32_t bufElems_ = 0;
};

} // namespace AscendC

/**
 * 算子入口：
 *   gcd123(self, other, out, workspace, tiling)
 */
extern "C" __global__ __aicore__ void gcd123(GM_ADDR self, GM_ADDR other,
                                             GM_ADDR out, GM_ADDR workspace,
                                             GM_ADDR tiling)
{
    AscendC::KernelGcd123 op;
    op.Init(self, other, out, tiling);
    op.Process();
}
