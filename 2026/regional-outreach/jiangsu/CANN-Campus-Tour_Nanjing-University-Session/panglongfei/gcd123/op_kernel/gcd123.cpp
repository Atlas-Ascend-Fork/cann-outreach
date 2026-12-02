/**
 * @file gcd123.cpp
 *
 * AscendC kernel for the Gcd123 operator.
 *
 * Computes, element-wise over a 4D ND broadcast:
 *   out[i] = gcd(round(|self[i]|), round(|other[i]|))
 *
 * self and other are float16. GCD is an integer operation, so each half value
 * is converted to its absolute value, rounded to the nearest integer (ties
 * away from zero), and the Euclidean algorithm is applied; the result is
 * written back as float16. Zeros are handled naturally:
 *   gcd(0, a) == gcd(a, 0) == |a| ,  gcd(0, 0) == 0 .
 * NaN inputs are treated as 0; +/-Inf are clamped to the float16 maximum.
 *
 * Parallelism and memory:
 *   - The flattened output index range [0, totalLength) is split across the
 *     AI cores via (GetBlockNum, GetBlockIdx). Each core's range starts on a
 *     64-byte boundary: GM scalar writes (GlobalTensor::SetValue) dirty whole
 *     64-byte DataCache lines, so two cores writing into the same line would
 *     clobber each other's dirty copies.
 *   - For each linear output index the kernel maps it to 4D indices
 *     (i4, i3, i2, i1) in the output shape, then to the corresponding
 *     self/other linear indices using the broadcast relation (an input
 *     dimension of size 1 always reads index 0).
 *
 * Correctness note: element-wise scalar GM access is correct for every
 * broadcast shape and is the simplest portable implementation. For very large
 * tensors it can be reworked into a vectorized UB pipeline (DataCopy a block
 * to UB, compute, copy back) without changing the tiling contract.
 */
#include "kernel_operator.h"

#include "../../op_host/gcd123_tiling.h"

namespace {

using optiling::GCD123_NDIM;

// A 64-byte DataCache line expressed in float16 elements.
constexpr uint64_t HALF_CACHE_LINE_ELEMS = 32;

// Euclidean algorithm: gcd of two non-negative integers.
__aicore__ inline uint64_t EuclidGcd(uint64_t a, uint64_t b)
{
    while (b != 0) {
        const uint64_t r = a % b;
        a = b;
        b = r;
    }
    return a;
}

// float16 -> |round(value)| as uint64_t. Robust to NaN/Inf inputs.
__aicore__ inline uint64_t HalfToAbsInt(half value)
{
    const float fv = static_cast<float>(value);
    if (fv != fv) { // NaN
        return 0;
    }
    const float mag = (fv < 0.0f) ? -fv : fv;
    if (mag > 65504.0f) { // +/-Inf or beyond the float16 range
        return 65504;
    }
    // Round half up for the non-negative magnitude (away from zero).
    return static_cast<uint64_t>(mag + 0.5f);
}

// Row-major (last dimension fastest) element strides for a 4D shape.
__aicore__ inline void FillStrides(const int64_t *n, uint64_t *s)
{
    s[3] = 1;
    s[2] = static_cast<uint64_t>(n[3]);
    s[1] = s[2] * static_cast<uint64_t>(n[2]);
    s[0] = s[1] * static_cast<uint64_t>(n[1]);
}

struct KernelGcd123 {
    int64_t selfShape[4];
    int64_t otherShape[4];
    int64_t outShape[4];
    uint64_t selfStrides[4];
    uint64_t otherStrides[4];
    uint64_t outStrides[4];
    uint64_t blockStart;
    uint64_t blockEnd;

    AscendC::GlobalTensor<half> selfGm;
    AscendC::GlobalTensor<half> otherGm;
    AscendC::GlobalTensor<half> outGm;

    __aicore__ inline void Init(GM_ADDR self, GM_ADDR other, GM_ADDR out,
                                const optiling::Gcd123TilingData &tiling)
    {
        for (uint32_t i = 0; i < GCD123_NDIM; ++i) {
            selfShape[i] = tiling.selfShape[i];
            otherShape[i] = tiling.otherShape[i];
            outShape[i] = tiling.outShape[i];
        }
        FillStrides(selfShape, selfStrides);
        FillStrides(otherShape, otherStrides);
        FillStrides(outShape, outStrides);

        // Even split with a remainder; each core's range is aligned to a
        // 64-byte DataCache line (see the file header for why).
        const uint64_t totalLength = static_cast<uint64_t>(tiling.totalLength);
        const uint64_t blockNum = AscendC::GetBlockNum();
        const uint64_t blockIdx = AscendC::GetBlockIdx();
        uint64_t blockLength = (totalLength + blockNum - 1) / blockNum;
        blockLength = (blockLength + HALF_CACHE_LINE_ELEMS - 1) / HALF_CACHE_LINE_ELEMS *
                      HALF_CACHE_LINE_ELEMS;
        blockStart = blockIdx * blockLength;
        blockEnd = blockStart + blockLength;
        if (blockEnd > totalLength) {
            blockEnd = totalLength;
        }
        if (blockStart > totalLength) {
            blockStart = totalLength;
        }

        selfGm.SetGlobalBuffer((__gm__ half *)self);
        otherGm.SetGlobalBuffer((__gm__ half *)other);
        outGm.SetGlobalBuffer((__gm__ half *)out);
    }

    // Map a linear output index to the linear offset to read from an input
    // whose shape may be 1 in some dimensions. The output coordinate along a
    // broadcast dimension is reduced modulo the input dimension (1 -> 0).
    __aicore__ inline uint64_t BroadcastOffset(uint64_t lin, const int64_t *shape,
                                               const uint64_t *strides) const
    {
        // Decompose the linear output index into 4D indices (i4,i3,i2,i1).
        uint64_t r = lin;
        const uint64_t i4 = r / outStrides[0];
        r %= outStrides[0];
        const uint64_t i3 = r / outStrides[1];
        r %= outStrides[1];
        const uint64_t i2 = r / outStrides[2];
        r %= outStrides[2];
        const uint64_t i1 = r; // outStrides[3] == 1

        return (i4 % static_cast<uint64_t>(shape[0])) * strides[0] +
               (i3 % static_cast<uint64_t>(shape[1])) * strides[1] +
               (i2 % static_cast<uint64_t>(shape[2])) * strides[2] +
               (i1 % static_cast<uint64_t>(shape[3])) * strides[3];
    }

    __aicore__ inline void Process()
    {
        for (uint64_t lin = blockStart; lin < blockEnd; ++lin) {
            const uint64_t selfIdx = BroadcastOffset(lin, selfShape, selfStrides);
            const uint64_t otherIdx = BroadcastOffset(lin, otherShape, otherStrides);

            const uint64_t sv = HalfToAbsInt(selfGm.GetValue(selfIdx));
            const uint64_t ov = HalfToAbsInt(otherGm.GetValue(otherIdx));
            const uint64_t g = EuclidGcd(sv, ov);

            outGm.SetValue(lin, static_cast<half>(g));
        }
    }
};

} // namespace

extern "C" __global__ __aicore__ void
gcd123(GM_ADDR self, GM_ADDR other, GM_ADDR out, GM_ADDR workspace, GM_ADDR tiling)
{
    (void)workspace;
    GET_TILING_DATA(tiling_data, tiling);
    KernelGcd123 op;
    op.Init(self, other, out, tiling_data);
    op.Process();
}
