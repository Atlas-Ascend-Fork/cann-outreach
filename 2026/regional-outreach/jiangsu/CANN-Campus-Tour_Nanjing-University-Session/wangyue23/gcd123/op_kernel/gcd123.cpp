/*
 * gcd123 算子 kernel 侧实现（Ascend C 编程框架）：
 *   out = gcd(self, other)
 *
 * 算子规格：
 *   - 2 输入 self / other，1 输出 out，均为 fp16、ND 格式、4 维 shape [N4,N3,N2,N1]
 *   - self 与 other 需满足 broadcast 关系；out 的 shape 为 broadcast 后的 shape
 *
 * 实现要点：
 * 1. Broadcast 搬运（只用 DataCopy / Duplicate / GetValue，无需 Gather）：
 *    - 输出按"行"（最内维 N1 个连续元素）划分；每个核处理若干整行。
 *    - 行起点坐标 (i4,i3,i2) 由标量单元分解，输入偏移 = 坐标点乘该输入的
 *      有效 stride（host 侧已把广播维的 stride 置 0）。
 *    - 沿最内维按 ≤ CHUNK(2048) 元素的块做矢量搬运与计算：
 *        s3 == 1：块在源中连续，直接 DataCopy；
 *        s3 == 0：最内维广播，读 1 个元素后 Duplicate 填充整块。
 * 2. GCD 计算（固定迭代次数的欧几里得算法，无数据相关分支，全矢量实现）：
 *    a = |self|, b = |other|
 *    每次迭代：q = trunc(a / b)，r = a - b*q（r 经符号/越界修正保证落在 [0, b)），
 *              (a, b) <- (b==0 ? a : b, b==0 ? 0 : r)
 *    收敛后 a 即 gcd 结果。对输入为整数且不超过 fp16 精确表示范围（|x| <= 2048）的
 *    数据，结果精确；b == 0 时通过掩码保护（safeB = b==0 ? 1 : b）避免除零。
 */
#include "kernel_operator.h"
#include "../op_host/gcd123_tiling.h"
using namespace AscendC;

constexpr uint32_t CHUNK = 2048; // 沿最内维单次处理的元素数上限（UB 容量约束）

class KernelGcd123 {
public:
    __aicore__ inline KernelGcd123() {}

    __aicore__ inline void Init(GM_ADDR self, GM_ADDR other, GM_ADDR out, uint32_t totalLength,
        uint32_t coreRows, uint32_t maxIter,
        uint32_t n4, uint32_t n3, uint32_t n2, uint32_t n1,
        uint32_t selfS0, uint32_t selfS1, uint32_t selfS2, uint32_t selfS3,
        uint32_t otherS0, uint32_t otherS1, uint32_t otherS2, uint32_t otherS3)
    {
        this->totalLength = totalLength;
        this->coreRows = coreRows;
        this->maxIter = maxIter;
        this->n4 = n4;
        this->n3 = n3;
        this->n2 = n2;
        this->n1 = n1;
        this->selfS0 = selfS0;
        this->selfS1 = selfS1;
        this->selfS2 = selfS2;
        this->selfS3 = selfS3;
        this->otherS0 = otherS0;
        this->otherS1 = otherS1;
        this->otherS2 = otherS2;
        this->otherS3 = otherS3;

        selfGm.SetGlobalBuffer((__gm__ half*)self, totalLength);
        otherGm.SetGlobalBuffer((__gm__ half*)other, totalLength);
        outGm.SetGlobalBuffer((__gm__ half*)out, totalLength);

        pipe.InitBuffer(selfBuf, CHUNK * sizeof(half));
        pipe.InitBuffer(otherBuf, CHUNK * sizeof(half));
        pipe.InitBuffer(aBuf0, CHUNK * sizeof(half));
        pipe.InitBuffer(bBuf0, CHUNK * sizeof(half));
        pipe.InitBuffer(aBuf1, CHUNK * sizeof(half));
        pipe.InitBuffer(bBuf1, CHUNK * sizeof(half));
        pipe.InitBuffer(qBuf, CHUNK * sizeof(half));
        pipe.InitBuffer(tBuf, CHUNK * sizeof(half));
        pipe.InitBuffer(rBuf, CHUNK * sizeof(half));
        pipe.InitBuffer(rPlusBBuf, CHUNK * sizeof(half));
        pipe.InitBuffer(rMinusBBuf, CHUNK * sizeof(half));
        pipe.InitBuffer(safeBBuf, CHUNK * sizeof(half));
        pipe.InitBuffer(zeroBuf, CHUNK * sizeof(half));
        pipe.InitBuffer(oneBuf, CHUNK * sizeof(half));
        pipe.InitBuffer(qIntBuf, CHUNK * sizeof(int32_t));
        pipe.InitBuffer(maskZeroBuf, CHUNK * sizeof(uint8_t));
        pipe.InitBuffer(maskNegBuf, CHUNK * sizeof(uint8_t));
        pipe.InitBuffer(maskGeBuf, CHUNK * sizeof(uint8_t));

        half zero = static_cast<half>(0.0f);
        half one = static_cast<half>(1.0f);
        Duplicate(zeroBuf.Get<half>(), zero, CHUNK);
        Duplicate(oneBuf.Get<half>(), one, CHUNK);
    }

    __aicore__ inline void Process()
    {
        uint32_t blockIdx = GetBlockIdx();
        uint64_t rowStart = static_cast<uint64_t>(blockIdx) * coreRows;
        uint64_t rowEnd = rowStart + coreRows;
        if (rowEnd > static_cast<uint64_t>(n4) * n3 * n2) {
            rowEnd = static_cast<uint64_t>(n4) * n3 * n2;
        }

        for (uint64_t r = rowStart; r < rowEnd; r++) {
            // 行号分解为 4 维坐标（标量单元执行）
            uint32_t i2 = static_cast<uint32_t>(r % n2);
            uint32_t t = static_cast<uint32_t>(r / n2);
            uint32_t i3 = t % n3;
            uint32_t i4 = t / n3;
            uint32_t selfBase = i4 * selfS0 + i3 * selfS1 + i2 * selfS2;
            uint32_t otherBase = i4 * otherS0 + i3 * otherS1 + i2 * otherS2;
            uint32_t outOffset = static_cast<uint32_t>(r) * n1;

            for (uint32_t off = 0; off < n1; off += CHUNK) {
                uint32_t count = n1 - off;
                if (count > CHUNK) {
                    count = CHUNK;
                }
                LoadChunk(selfGm, selfBuf, selfS3, selfBase, off, count);
                LoadChunk(otherGm, otherBuf, otherS3, otherBase, off, count);
                LocalTensor<half> res = GcdCompute(selfBuf.Get<half>(), otherBuf.Get<half>(), count);
                DataCopy(outGm[outOffset + off], res, count);
            }
        }
    }

private:
    // 搬入一个最内维块：s3 == 1 时源中连续；s3 == 0 时最内维广播（整块取同一元素）。
    __aicore__ inline void LoadChunk(const GlobalTensor<half>& xGm, TBuf<TPosition::VECCALC>& buf,
        uint32_t s3, uint32_t base, uint32_t off, uint32_t count)
    {
        if (s3 == 1) {
            DataCopy(buf.Get<half>(), xGm[base + off], count);
        } else {
            half v = xGm.GetValue(base);
            Duplicate(buf.Get<half>(), v, count);
        }
    }

    // 矢量 GCD：a = |self|, b = |other|，固定 maxIter 次迭代的欧几里得算法。
    // 返回值：存放结果的 LocalTensor，元素个数为入参 count。
    __aicore__ inline LocalTensor<half> GcdCompute(const LocalTensor<half>& selfLocal,
        const LocalTensor<half>& otherLocal, uint32_t count)
    {
        LocalTensor<half> a0 = aBuf0.Get<half>();
        LocalTensor<half> b0 = bBuf0.Get<half>();
        LocalTensor<half> a1 = aBuf1.Get<half>();
        LocalTensor<half> b1 = bBuf1.Get<half>();
        LocalTensor<half> q = qBuf.Get<half>();
        LocalTensor<half> tmp = tBuf.Get<half>();
        LocalTensor<half> r = rBuf.Get<half>();
        LocalTensor<half> rPlusB = rPlusBBuf.Get<half>();
        LocalTensor<half> rMinusB = rMinusBBuf.Get<half>();
        LocalTensor<half> safeB = safeBBuf.Get<half>();
        LocalTensor<int32_t> qInt = qIntBuf.Get<int32_t>();
        LocalTensor<uint8_t> maskZero = maskZeroBuf.Get<uint8_t>();
        LocalTensor<uint8_t> maskNeg = maskNegBuf.Get<uint8_t>();
        LocalTensor<uint8_t> maskGe = maskGeBuf.Get<uint8_t>();

        Abs(a0, selfLocal, count);
        Abs(b0, otherLocal, count);
        LocalTensor<half> aCur = a0;
        LocalTensor<half> bCur = b0;
        LocalTensor<half> aNxt = a1;
        LocalTensor<half> bNxt = b1;

        for (uint32_t it = 0; it < maxIter; it++) {
            // safeB = (b == 0) ? 1 : b，防止除零
            Compare(maskZero, bCur, zeroBuf.Get<half>(), CMPMODE::EQ, count);
            Select(safeB, maskZero, oneBuf.Get<half>(), bCur, count);
            // q = trunc(a / b)：先矢量除，再 Cast 截断为 int32，最后转回 half
            Div(q, aCur, safeB, count);
            Cast(qInt, q, RoundMode::CAST_TRUNC, count);
            Cast(q, qInt, RoundMode::CAST_NONE, count);
            // r = a - b*q，随后修正到 [0, b)：r < 0 时 +b，r >= b 时 -b
            Mul(tmp, bCur, q, count);
            Sub(r, aCur, tmp, count);
            Compare(maskNeg, r, zeroBuf.Get<half>(), CMPMODE::LT, count);
            Add(rPlusB, r, bCur, count);
            Select(tmp, maskNeg, rPlusB, r, count);
            Compare(maskGe, tmp, bCur, CMPMODE::GE, count);
            Sub(rMinusB, tmp, bCur, count);
            Select(r, maskGe, rMinusB, tmp, count);
            // (a, b) <- (b == 0 ? a : b, b == 0 ? 0 : r)
            Select(aNxt, maskZero, aCur, bCur, count);
            Select(bNxt, maskZero, zeroBuf.Get<half>(), r, count);

            LocalTensor<half> swap = aCur;
            aCur = aNxt;
            aNxt = swap;
            swap = bCur;
            bCur = bNxt;
            bNxt = swap;
        }
        return aCur;
    }

private:
    TPipe pipe;
    TBuf<TPosition::VECCALC> selfBuf, otherBuf;
    TBuf<TPosition::VECCALC> aBuf0, bBuf0, aBuf1, bBuf1;
    TBuf<TPosition::VECCALC> qBuf, tBuf, rBuf, rPlusBBuf, rMinusBBuf, safeBBuf;
    TBuf<TPosition::VECCALC> zeroBuf, oneBuf;
    TBuf<TPosition::VECCALC> qIntBuf;
    TBuf<TPosition::VECCALC> maskZeroBuf, maskNegBuf, maskGeBuf;
    GlobalTensor<half> selfGm, otherGm, outGm;

    uint32_t totalLength;
    uint32_t coreRows;
    uint32_t maxIter;
    uint32_t n4;
    uint32_t n3;
    uint32_t n2;
    uint32_t n1;
    uint32_t selfS0, selfS1, selfS2, selfS3;
    uint32_t otherS0, otherS1, otherS2, otherS3;
};

// 算子核函数入口：参数顺序固定为 输入、输出、workspace、tiling，勿调整。
// 函数名由算子工程约定为 <op小写名>_custom。
extern "C" __global__ __aicore__ void gcd123_custom(GM_ADDR self, GM_ADDR other, GM_ADDR out,
    GM_ADDR workspace, GM_ADDR tiling)
{
    GET_TILING_DATA(tilingData, tiling);
    if (workspace == nullptr) {
        return;
    }
    SetSysWorkspace(workspace);
    KernelGcd123 op;
    op.Init(self, other, out, tilingData.totalLength, tilingData.coreRows, tilingData.maxIter,
        tilingData.n4, tilingData.n3, tilingData.n2, tilingData.n1,
        tilingData.selfS0, tilingData.selfS1, tilingData.selfS2, tilingData.selfS3,
        tilingData.otherS0, tilingData.otherS1, tilingData.otherS2, tilingData.otherS3);
    if (TILING_KEY_IS(1)) {
        op.Process();
    }
}
