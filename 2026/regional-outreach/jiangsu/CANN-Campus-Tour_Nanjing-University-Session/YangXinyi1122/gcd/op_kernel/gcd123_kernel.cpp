/**
 * @file gcd123_kernel.cpp
 * @brief gcd123 算子核函数实现（AscendC，AI Core 向量核）
 *
 * 算子规格：
 *   - 输入  self  : float16, ND, 4 维 [N4, N3, N2, N1]
 *   - 输入  other : float16, ND, 4 维 [N4, N3, N2, N1]，与 self 满足 broadcast 关系
 *   - 输出  out   : float16, ND, 4 维，shape 为 self 与 other broadcast 后的 shape
 *   - 语义  out = gcd( trunc(self), trunc(other) )，详见 gcd123_math.h
 *
 * 实现要点：
 *   1. 多核切分：输出张量按线性区间均分给 GetBlockNum() 个 AI Core，余数核各多分 1 个元素；
 *   2. broadcast：逐输出元素计算其在 self / other 中的源下标（Gcd123MapIndex），
 *      输入某维为 1 时该维下标折叠为 0；
 *   3. 数据访问：使用 GlobalTensor 的标量 GetValue/SetValue 读写 GM（经 DataCache），
 *      天然支持任意 broadcast 偏移与任意地址对齐，无需 DataCopy 的 32B 对齐约束；
 *   4. 计算：half -> float -> 取整/去符号 -> 欧几里得算法求 GCD -> 转回 half。
 *
 * 性能说明与向量化升级路径见 README.md。
 */
#include "kernel_operator.h"
#include "gcd123_tiling.h"
#include "../gcd123_math.h"

/* 单元素 GCD 计算：half 输入 -> half 输出（内部经 float 域） */
__aicore__ inline half Gcd123Element(half a, half b)
{
    const float va = static_cast<float>(a);
    const float vb = static_cast<float>(b);
    const float g = Gcd123GcdValue(va, vb);
    return static_cast<half>(g);
}

/* 算子类：封装初始化（Init）与核心处理（Process） */
class KernelGcd123
{
public:
    __aicore__ inline KernelGcd123() {}

    /*
     * 初始化：绑定 GM 上的输入/输出张量，缓存 tiling 数据
     * self/other/out 为 GM 地址（GM_ADDR），tiling 为已解析的 TilingData
     */
    __aicore__ inline void Init(GM_ADDR self, GM_ADDR other, GM_ADDR out, const Gcd123TilingData &tiling)
    {
        this->tiling_ = tiling;
        this->selfSize_ = tiling.selfN1 * tiling.selfN2 * tiling.selfN3 * tiling.selfN4;
        this->otherSize_ = tiling.otherN1 * tiling.otherN2 * tiling.otherN3 * tiling.otherN4;
        this->selfGm_.SetGlobalBuffer((__gm__ half *)self, this->selfSize_);
        this->otherGm_.SetGlobalBuffer((__gm__ half *)other, this->otherSize_);
        this->outGm_.SetGlobalBuffer((__gm__ half *)out, tiling.outSize);
    }

    /*
     * 核心处理：本核负责 [coreStart, coreEnd) 区间的输出元素
     */
    __aicore__ inline void Process()
    {
        if (tiling_.outSize == 0u) {
            return;
        }
        const uint32_t coreNum = AscendC::GetBlockNum();
        if (coreNum == 0u) {
            return;
        }
        const uint32_t coreIdx = AscendC::GetBlockIdx();

        /* 输出线性区间均分：前 rem 个核各多处理 1 个元素 */
        const uint32_t total = tiling_.outSize;
        const uint32_t base = total / coreNum;
        const uint32_t rem = total % coreNum;
        const uint32_t start = coreIdx * base + (coreIdx < rem ? coreIdx : rem);
        const uint32_t end = start + base + (coreIdx < rem ? 1u : 0u);

        const Gcd123TilingData &t = this->tiling_;
        const Gcd123Strides selfSt = Gcd123MakeStrides(t.selfN1, t.selfN2, t.selfN3, t.selfN4);
        const Gcd123Strides otherSt = Gcd123MakeStrides(t.otherN1, t.otherN2, t.otherN3, t.otherN4);

        for (uint32_t i = start; i < end; ++i) {
            /* 输出线性下标 -> self / other 的源下标（broadcast 映射） */
            const uint32_t selfIdx =
                Gcd123MapIndex(i, t.outN1, t.outN2, t.outN3, t.outN4,
                               t.selfN1, t.selfN2, t.selfN3, t.selfN4, selfSt);
            const uint32_t otherIdx =
                Gcd123MapIndex(i, t.outN1, t.outN2, t.outN3, t.outN4,
                               t.otherN1, t.otherN2, t.otherN3, t.otherN4, otherSt);

            /* 读输入 -> 计算 GCD -> 写输出（标量 GM 访问，任意对齐安全） */
            const half a = this->selfGm_.GetValue(selfIdx);
            const half b = this->otherGm_.GetValue(otherIdx);
            this->outGm_.SetValue(i, Gcd123Element(a, b));
        }
    }

private:
    Gcd123TilingData tiling_; /* tiling 数据 */
    uint32_t selfSize_;       /* self 总元素数 */
    uint32_t otherSize_;      /* other 总元素数 */
    AscendC::GlobalTensor<half> selfGm_;   /* 输入 self 的 GM 张量视图 */
    AscendC::GlobalTensor<half> otherGm_;  /* 输入 other 的 GM 张量视图 */
    AscendC::GlobalTensor<half> outGm_;    /* 输出 out 的 GM 张量视图 */
};

/*
 * 核函数入口
 * 参数顺序：输入(self, other) -> 输出(out) -> workspace -> tiling（框架约定，勿调整）
 */
extern "C" __global__ __aicore__ void gcd123(GM_ADDR self, GM_ADDR other, GM_ADDR out, GM_ADDR workspace,
                                             GM_ADDR tiling)
{
    Gcd123TilingData tilingData = {};
    GET_GCD123_TILING_DATA(tilingData, tiling);

    KernelGcd123 op;
    op.Init(self, other, out, tilingData);
    op.Process();
}

/*
 * Kernel 直调封装（供 kernel 单元测试直接调用，见 test/kernel/gcd123_kernel_test.cpp）
 */
#ifndef __CCE_KT_TEST__
void gcd123_do(uint32_t blockDim, void *l2ctrl, void *stream,
               uint8_t *self, uint8_t *other, uint8_t *out,
               uint8_t *workspace, uint8_t *tiling)
{
    gcd123<<<blockDim, l2ctrl, stream>>>(self, other, out, workspace, tiling);
}
#endif /* __CCE_KT_TEST__ */
