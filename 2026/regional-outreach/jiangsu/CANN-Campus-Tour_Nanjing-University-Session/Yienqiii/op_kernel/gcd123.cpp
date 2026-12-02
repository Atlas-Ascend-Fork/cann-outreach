/**
 * \file gcd123.cpp
 * \brief Gcd123 算子核函数实现（Ascend C 框架）
 *
 * 算子: out = gcd(self, other)
 *  - 2 输入 self/other，1 输出 out；float16、ND、4 维 shape
 *  - self 与 other 需满足 Broadcast 关系，out 的 shape 为两者 Broadcast 结果
 *
 * 计算语义（float16 输入）:
 *  1. 每个输入元素先按向零截断转为整数，再取绝对值；
 *  2. NaN 与 ±Inf 按 0 处理；
 *  3. 使用欧几里得算法求最大公约数，gcd(0, 0) 定义为 0；
 *  4. 结果不超过 65504（float16 最大有限值），转回 float16 输出。
 *
 * 实现思路:
 *  - 将输出按最内维拆成“行”（长度 N1），行号 (r0,r1,r2) 映射到 self/other 的
 *    GM 偏移采用广播步长（size 为 1 的维度步长为 0，取值不推进）；
 *  - 每行按 TILE_LENGTH(32) 分块搬运计算；最内维广播的输入只读 1 个元素并用
 *    Fill 填充整块，避免越界读；
 *  - GCD 为数据依赖的循环计算，采用标量欧几里得循环实现，正确性优先。
 */

#include "kernel_operator.h"

using namespace AscendC;

constexpr uint32_t TILE_LENGTH = 32U;   // 每块元素个数，对应一个矢量数据块
constexpr int32_t BUFFER_NUM = 2;       // 每个队列的 buffer 数（双缓冲）

// float16 值转 GCD 用的非负整数（NaN/±Inf -> 0，向零截断 + 绝对值）
__aicore__ inline uint32_t ToGcdInt(half v)
{
    float f = (float)v;
    if (f != f) {
        return 0U;   // NaN
    }
    if (f > 65504.0f || f < -65504.0f) {
        return 0U;   // ±Inf（fp16 最大有限值为 65504）
    }
    int32_t i = (int32_t)f;   // 向零截断
    return (i < 0) ? (uint32_t)(-i) : (uint32_t)i;
}

// 欧几里得算法求最大公约数
__aicore__ inline uint32_t GcdScalar(uint32_t a, uint32_t b)
{
    while (b != 0U) {
        uint32_t t = a % b;
        a = b;
        b = t;
    }
    return a;
}

class KernelGcd123 {
public:
    __aicore__ inline KernelGcd123() {}

    __aicore__ inline void Init(GM_ADDR self, GM_ADDR other, GM_ADDR out, uint32_t outLen, uint32_t selfLen,
                                uint32_t otherLen, uint32_t n1, uint32_t n2, uint32_t n3, uint32_t n4,
                                uint32_t sStride0, uint32_t sStride1, uint32_t sStride2, uint32_t sStride3,
                                uint32_t oStride0, uint32_t oStride1, uint32_t oStride2, uint32_t oStride3)
    {
        this->n1 = n1;
        this->n2 = n2;
        this->n3 = n3;
        this->n4 = n4;
        this->sStride0 = sStride0;
        this->sStride1 = sStride1;
        this->sStride2 = sStride2;
        this->sStride3 = sStride3;
        this->oStride0 = oStride0;
        this->oStride1 = oStride1;
        this->oStride2 = oStride2;
        this->oStride3 = oStride3;

        // 行（N4*N3*N2）在各 AI Core 间均分
        uint32_t blockNum = GetBlockNum();
        uint32_t blockIdx = GetBlockIdx();
        uint32_t rows = this->n4 * this->n3 * this->n2;
        uint32_t baseRows = rows / blockNum;
        uint32_t extra = rows % blockNum;
        this->startRow = blockIdx * baseRows + ((blockIdx < extra) ? blockIdx : extra);
        this->rowCount = baseRows + ((blockIdx < extra) ? 1U : 0U);
        this->tilesPerRow = (this->n1 + TILE_LENGTH - 1U) / TILE_LENGTH;
        this->totalTiles = this->rowCount * this->tilesPerRow;

        selfGm.SetGlobalBuffer((__gm__ half *)self, selfLen);
        otherGm.SetGlobalBuffer((__gm__ half *)other, otherLen);
        outGm.SetGlobalBuffer((__gm__ half *)out, outLen);

        pipe.InitBuffer(inQueueSelf, BUFFER_NUM, TILE_LENGTH * sizeof(half));
        pipe.InitBuffer(inQueueOther, BUFFER_NUM, TILE_LENGTH * sizeof(half));
        pipe.InitBuffer(outQueueOut, BUFFER_NUM, TILE_LENGTH * sizeof(half));
        pipe.InitBuffer(tmpQue, 1, TILE_LENGTH * sizeof(half));
    }

    __aicore__ inline void Process()
    {
        for (uint32_t i = 0; i < this->totalTiles; ++i) {
            uint32_t row = this->startRow + i / this->tilesPerRow;
            uint32_t tileInRow = i % this->tilesPerRow;
            // 行号分解为 4 维坐标 (r0, r1, r2)
            uint32_t r2 = row % this->n2;
            uint32_t r1 = (row / this->n2) % this->n3;
            uint32_t r0 = row / (this->n2 * this->n3);
            // Broadcast 后的输入 GM 偏移：步长为 0 的维度不推进
            uint32_t selfBase = r0 * this->sStride0 + r1 * this->sStride1 + r2 * this->sStride2
                                + tileInRow * TILE_LENGTH * this->sStride3;
            uint32_t otherBase = r0 * this->oStride0 + r1 * this->oStride1 + r2 * this->oStride2
                                 + tileInRow * TILE_LENGTH * this->oStride3;
            uint32_t remain = this->n1 - tileInRow * TILE_LENGTH;
            uint32_t cnt = (remain < TILE_LENGTH) ? remain : TILE_LENGTH;
            uint32_t outOffset = row * this->n1 + tileInRow * TILE_LENGTH;

            CopyIn(selfBase, otherBase, cnt);
            Compute(cnt);
            CopyOut(outOffset, cnt);
        }
    }

private:
    // 最内维未广播则连续搬运；已广播则只读 1 个元素并填充整块，避免越界读
    __aicore__ inline void CopyOrBroadcast(LocalTensor<half> &dst, GlobalTensor<half> &gm, uint32_t base,
                                           uint32_t innerStride, uint32_t cnt)
    {
        if (innerStride > 0U) {
            DataCopy(dst, gm[base], cnt);
        } else {
            LocalTensor<half> one = tmpQue.Get<half>();
            DataCopy(one, gm[base], 1);
            Fill(dst, one.GetValue(0), cnt);
        }
    }

    __aicore__ inline void CopyIn(uint32_t selfBase, uint32_t otherBase, uint32_t cnt)
    {
        LocalTensor<half> selfLocal = inQueueSelf.AllocTensor<half>();
        LocalTensor<half> otherLocal = inQueueOther.AllocTensor<half>();
        CopyOrBroadcast(selfLocal, selfGm, selfBase, this->sStride3, cnt);
        CopyOrBroadcast(otherLocal, otherGm, otherBase, this->oStride3, cnt);
        inQueueSelf.EnQue(selfLocal);
        inQueueOther.EnQue(otherLocal);
    }

    __aicore__ inline void Compute(uint32_t cnt)
    {
        LocalTensor<half> selfLocal = inQueueSelf.DeQue<half>();
        LocalTensor<half> otherLocal = inQueueOther.DeQue<half>();
        LocalTensor<half> outLocal = outQueueOut.AllocTensor<half>();
        for (uint32_t i = 0; i < cnt; ++i) {
            uint32_t a = ToGcdInt(selfLocal.GetValue(i));
            uint32_t b = ToGcdInt(otherLocal.GetValue(i));
            outLocal.SetValue(i, (float)GcdScalar(a, b));
        }
        outQueueOut.EnQue<half>(outLocal);
        inQueueSelf.FreeTensor(selfLocal);
        inQueueOther.FreeTensor(otherLocal);
    }

    __aicore__ inline void CopyOut(uint32_t outOffset, uint32_t cnt)
    {
        LocalTensor<half> outLocal = outQueueOut.DeQue<half>();
        DataCopy(outGm[outOffset], outLocal, cnt);
        outQueueOut.FreeTensor(outLocal);
    }

private:
    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> inQueueSelf;
    TQue<QuePosition::VECIN, BUFFER_NUM> inQueueOther;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outQueueOut;
    TQue<QuePosition::VECCALC, 1> tmpQue;
    GlobalTensor<half> selfGm;
    GlobalTensor<half> otherGm;
    GlobalTensor<half> outGm;
    uint32_t n1, n2, n3, n4;
    uint32_t sStride0, sStride1, sStride2, sStride3;
    uint32_t oStride0, oStride1, oStride2, oStride3;
    uint32_t startRow;
    uint32_t rowCount;
    uint32_t tilesPerRow;
    uint32_t totalTiles;
};

extern "C" __global__ __aicore__ void gcd123(GM_ADDR self, GM_ADDR other, GM_ADDR out, GM_ADDR workspace,
                                             GM_ADDR tiling)
{
    GET_TILING_DATA(tilingData, tiling);
    KernelGcd123 op;
    op.Init(self, other, out, tilingData.outLen, tilingData.selfLen, tilingData.otherLen,
            tilingData.n1, tilingData.n2, tilingData.n3, tilingData.n4,
            tilingData.sStride0, tilingData.sStride1, tilingData.sStride2, tilingData.sStride3,
            tilingData.oStride0, tilingData.oStride1, tilingData.oStride2, tilingData.oStride3);
    if (TILING_KEY_IS(1)) {
        op.Process();
    }
}
