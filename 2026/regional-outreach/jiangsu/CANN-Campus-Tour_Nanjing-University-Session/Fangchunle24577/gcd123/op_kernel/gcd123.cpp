/**
 * @file gcd123.cpp
 * @brief Gcd123 算子 AscendC 内核：两个 4D float16 张量逐元素求最大公约数（GCD），支持广播。
 *
 * 计算语义：
 *   - 将 float16 输入截断为 int32，取绝对值后做欧几里得辗转相除法
 *   - gcd(0, 0) = 0；gcd(0, x) = |x|；负数按绝对值参与计算
 *   - 结果为 int32，转回 float16 输出
 *
 * 广播规则（4D，ND 格式，行主序扁平化）：
 *   - self  shape = [s4, s3, s2, s1]
 *   - other shape = [t4, t3, t2, t1]
 *   - out   shape = [o4, o3, o2, o1]，其中 o_k = (x_k == 1) ? y_k : x_k
 *   - 行 r 编码 (d4, d3, d2)，输出行内偏移 i 编码 d1：
 *       out[r * o1 + i] = gcd(self[(d4%s4)*s3*s2 + (d3%s3)*s2 + (d2%s2)]*s1 + (i%s1)],
 *                         gcd(other 对应行基址 + (i%t1)])
 *   - 广播维（尺寸 1）上索引恒为 0
 *
 * 内核参数说明：
 *   self/other/out 为张量 GM 地址；其余 12 个参数为三个张量的 4D 形状各维
 *   (d4,d3,d2,d1)，由宿主侧按算子定义填充（见 op_host/gcd123.json）。
 */
#include "kernel_operator.h"

using namespace AscendC;

/** 单次块搬运的元素个数（fp16）。三个 UB 缓冲共 96KB，适配 128KB/256KB UB */
static constexpr int32_t CHUNK = 16384;

__shared__ __align__(32) uint8_t selfUB[CHUNK * sizeof(__half)];
__shared__ __align__(32) uint8_t otherUB[CHUNK * sizeof(__half)];
__shared__ __align__(32) uint8_t outUB[CHUNK * sizeof(__half)];

/** float16 -> int32（截断） */
__aicore__ static inline int32_t ToInt32(const __half &h)
{
    return static_cast<int32_t>(static_cast<float>(h));
}

/** int32 -> float16（截断，输入值域 [-65504, 65504] 内可精确表示） */
__aicore__ static inline __half ToHalf(int32_t v)
{
    return static_cast<__half>(static_cast<float>(v));
}

/** 欧几里得 GCD，负数取绝对值；gcd(0,0) 约定为 0 */
__aicore__ static inline int32_t Gcd32(int32_t a, int32_t b)
{
    if (a < 0) {
        a = -a;
    }
    if (b < 0) {
        b = -b;
    }
    while (b != 0) {
        const int32_t t = a % b;
        a = b;
        b = t;
    }
    return a;
}

/**
 * 输出第 r 行（最内维长度为 o1 的一行）在输入形状 s 中的行首扁平元素偏移。
 * r 编码 (d4, d3, d2)；输入某维为 1 时，该维索引恒为 0（广播）。
 */
__aicore__ static inline int64_t RowBase(int64_t r, int32_t o3, int32_t o2,
                                         int32_t s4, int32_t s3, int32_t s2, int32_t s1)
{
    const int64_t d4 = r / ((int64_t)o3 * o2);
    const int64_t d3 = (r / o2) % o3;
    const int64_t d2 = r % o2;
    const int64_t rowIdx = (d4 % s4) * (int64_t)s3 * s2 + (d3 % s3) * (int64_t)s2 + (d2 % s2);
    return rowIdx * s1;
}

extern "C" __global__ __aicore__ void gcd123(GM_ADDR self, GM_ADDR other, GM_ADDR out,
                                             int32_t s4, int32_t s3, int32_t s2, int32_t s1,
                                             int32_t t4, int32_t t3, int32_t t2, int32_t t1,
                                             int32_t o4, int32_t o3, int32_t o2, int32_t o1)
{
    const int64_t totalRows = (int64_t)o4 * o3 * o2;
    const int32_t coreIdx = GetBlockIdx();
    const int32_t coreNum = GetBlockNum();

    Tensor<__half> selfLocal, selfGlobal;
    Tensor<__half> otherLocal, otherGlobal;
    Tensor<__half> outLocal, outGlobal;
    selfLocal.SetLocalBuffer(reinterpret_cast<__half *>(selfUB));
    otherLocal.SetLocalBuffer(reinterpret_cast<__half *>(otherUB));
    outLocal.SetLocalBuffer(reinterpret_cast<__half *>(outUB));

    __half *selfUBp = reinterpret_cast<__half *>(selfUB);
    __half *otherUBp = reinterpret_cast<__half *>(otherUB);
    __half *outUBp = reinterpret_cast<__half *>(outUB);

    // 多核按输出行并行：第 coreIdx 个核处理行 coreIdx, coreIdx+coreNum, ...
    for (int64_t r = coreIdx; r < totalRows; r += coreNum) {
        const int64_t selfBase = RowBase(r, o3, o2, s4, s3, s2, s1);
        const int64_t otherBase = RowBase(r, o3, o2, t4, t3, t2, t1);
        const int64_t outBase = r * o1;

        // 行内按 CHUNK 分块：广播规则保证最内维要么连续（s1==o1），
        // 要么整行取 1 个元素（s1==1），因此每块输入均为连续区段，可整体 CopyIn。
        for (int32_t c = 0; c < o1; c += CHUNK) {
            const int32_t n = (o1 - c) < CHUNK ? (o1 - c) : CHUNK;

            selfGlobal.SetGlobalBuffer(reinterpret_cast<__gm__ __half *>(self) +
                                       selfBase + ((s1 == 1) ? 0 : c));
            otherGlobal.SetGlobalBuffer(reinterpret_cast<__gm__ __half *>(other) +
                                        otherBase + ((t1 == 1) ? 0 : c));
            CopyIn(selfLocal, selfGlobal, (s1 == 1) ? 1 : n);
            CopyIn(otherLocal, otherGlobal, (t1 == 1) ? 1 : n);

            for (int32_t i = 0; i < n; i++) {
                const __half sv = (s1 == 1) ? selfUBp[0] : selfUBp[i];
                const __half ov = (t1 == 1) ? otherUBp[0] : otherUBp[i];
                outUBp[i] = ToHalf(Gcd32(ToInt32(sv), ToInt32(ov)));
            }

            outGlobal.SetGlobalBuffer(reinterpret_cast<__gm__ __half *>(out) + outBase + c);
            CopyOut(outLocal, outGlobal, n);
        }
    }
}
