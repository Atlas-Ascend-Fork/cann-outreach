/**
 * @file gcd123_kernel.cpp
 * @brief gcd123 算子 Kernel 侧实现（AscendC）。
 *
 * 功能：对 self / other 两个 float16 张量按元素求最大公约数（GCD），
 *       结果写入 out，支持 4 维 [N4,N3,N2,N1] 的 NumPy 风格广播。
 *
 * 计算语义（与 Host 侧 / 参考实现保持一致）：
 *   a     = |trunc(self[i])|    （向零截断取整 + 取绝对值）
 *   b     = |trunc(other[i])|
 *   out[i] = gcd(a, b)          （欧几里得算法）
 */

#include "kernel_operator.h"

#include "gcd123_tiling.h"

using namespace AscendC;

namespace {

/// @brief 两个非负整数的最大公约数（欧几里得算法）
inline uint32_t EuclidGcd(uint32_t a, uint32_t b)
{
    while (b != 0u) {
        const uint32_t t = a % b;
        a = b;
        b = t;
    }
    return a;
}

/// @brief 半精度值向零截断取整并取绝对值，转为 uint32
inline uint32_t HalfToAbsUint(__half x)
{
    float f = static_cast<float>(x);
    if (f < 0.0f) {
        f = -f;
    }
    return static_cast<uint32_t>(f);  // 向零截断
}

/// @brief 整数（GCD 结果）转半精度
inline __half UintToHalf(uint32_t v)
{
    return static_cast<__half>(static_cast<float>(v));
}

}  // namespace

/**
 * @brief gcd123 算子入口
 *
 * @param self     输入 self  （float16, ND, 4D）GM 地址
 * @param other    输入 other （float16, ND, 4D）GM 地址
 * @param out      输出       （float16, ND, 4D，广播后形状）GM 地址
 * @param tilingGm tiling 数据 GM 地址（Host 侧生成）
 */
extern "C" __global__ void gcd123(GM_ADDR self, GM_ADDR other, GM_ADDR out, GM_ADDR tilingGm)
{
    // ==========================================================
    // 1. 读取 tiling 数据：GM -> UB，抽取为局部标量后释放
    // ==========================================================
    TPipe pipe;
    TBuf<AscendCPosition::L> tilingBuf;
    pipe.InitBuffer(tilingBuf, sizeof(gcd123::Gcd123TilingData));
    DataCopy(tilingBuf, tilingGm, sizeof(gcd123::Gcd123TilingData));
    pipe.WaitAll();  // 等待 tiling 数据就绪

    const gcd123::Gcd123TilingData *td =
        reinterpret_cast<const gcd123::Gcd123TilingData *>(tilingBuf.Get());
    const uint32_t o4 = td->outShape.dim4;
    const uint32_t o3 = td->outShape.dim3;
    const uint32_t o2 = td->outShape.dim2;
    const uint32_t o1 = td->outShape.dim1;
    const uint32_t s4 = td->selfShape.dim4;
    const uint32_t s3 = td->selfShape.dim3;
    const uint32_t s2 = td->selfShape.dim2;
    const uint32_t s1 = td->selfShape.dim1;
    const uint32_t t4 = td->otherShape.dim4;
    const uint32_t t3 = td->otherShape.dim3;
    const uint32_t t2 = td->otherShape.dim2;
    const uint32_t t1 = td->otherShape.dim1;
    const uint32_t total   = td->outTotalCount;
    const uint32_t coreNum = (td->coreCount == 0u) ? 1u : td->coreCount;
    pipe.FreeBuffer(tilingBuf);

    const uint32_t selfCount  = s4 * s3 * s2 * s1;
    const uint32_t otherCount = t4 * t3 * t2 * t1;

    // ==========================================================
    // 2. 申请 UB 缓冲并整体载入输入
    //    （演示 / 教学场景假设张量规模在 UB 容量范围内；
    //      生产环境可沿最外层维度分块 tiling 以支持更大张量）
    // ==========================================================
    TBuf<AscendCPosition::A> selfBuf;
    TBuf<AscendCPosition::B> otherBuf;
    TBuf<AscendCPosition::C> outBuf;
    pipe.InitBuffer(selfBuf,  selfCount  * sizeof(__half));
    pipe.InitBuffer(otherBuf, otherCount * sizeof(__half));
    pipe.InitBuffer(outBuf,   total      * sizeof(__half));

    DataCopy(selfBuf,  self,  selfCount  * sizeof(__half));
    DataCopy(otherBuf, other, otherCount * sizeof(__half));
    pipe.WaitAll();  // 等待输入数据就绪

    const __half *selfLocal  = static_cast<const __half *>(selfBuf.Get());
    const __half *otherLocal = static_cast<const __half *>(otherBuf.Get());
    __half *outLocal         = static_cast<__half *>(outBuf.Get());

    // ==========================================================
    // 3. 计算当前 AI Core 负责的输出线性下标区间 [start, end)
    // ==========================================================
    const uint32_t coreId = GetBlockDim();  // 当前 AI Core 编号
    const uint32_t per    = (total + coreNum - 1u) / coreNum;
    uint32_t start = coreId * per;
    uint32_t end   = start + per;
    if (end > total)   end = total;
    if (start > total) start = total;

    // self / other 的步长（连续布局）
    const uint32_t sStride4 = s3 * s2 * s1;
    const uint32_t sStride3 = s2 * s1;
    const uint32_t sStride2 = s1;
    const uint32_t tStride4 = t3 * t2 * t1;
    const uint32_t tStride3 = t2 * t1;
    const uint32_t tStride2 = t1;

    // ==========================================================
    // 4. 逐元素 GCD 计算（含广播下标映射）
    // ==========================================================
    for (uint32_t idx = start; idx < end; ++idx) {
        // 4.1 输出线性下标 -> 4 维坐标 (c4, c3, c2, c1)
        uint32_t lin = idx;
        const uint32_t c1 = lin % o1; lin /= o1;
        const uint32_t c2 = lin % o2; lin /= o2;
        const uint32_t c3 = lin % o3; lin /= o3;
        const uint32_t c4 = lin;

        // 4.2 广播：输入中大小为 1 的维度，其坐标取 0（复制语义）
        const uint32_t sc4 = (s4 == 1u) ? 0u : c4;
        const uint32_t sc3 = (s3 == 1u) ? 0u : c3;
        const uint32_t sc2 = (s2 == 1u) ? 0u : c2;
        const uint32_t sc1 = (s1 == 1u) ? 0u : c1;
        const uint32_t selfIdx =
            sc4 * sStride4 + sc3 * sStride3 + sc2 * sStride2 + sc1;

        const uint32_t tc4 = (t4 == 1u) ? 0u : c4;
        const uint32_t tc3 = (t3 == 1u) ? 0u : c3;
        const uint32_t tc2 = (t2 == 1u) ? 0u : c2;
        const uint32_t tc1 = (t1 == 1u) ? 0u : c1;
        const uint32_t otherIdx =
            tc4 * tStride4 + tc3 * tStride3 + tc2 * tStride2 + tc1;

        // 4.3 向零截断 + 绝对值 -> 欧几里得 GCD -> 半精度写回
        const uint32_t a = HalfToAbsUint(selfLocal[selfIdx]);
        const uint32_t b = HalfToAbsUint(otherLocal[otherIdx]);
        outLocal[idx] = UintToHalf(EuclidGcd(a, b));
    }

    // ==========================================================
    // 5. 输出写回 GM
    // ==========================================================
    DataCopy(out, outBuf, total * sizeof(__half));
    pipe.WaitAll();
}
