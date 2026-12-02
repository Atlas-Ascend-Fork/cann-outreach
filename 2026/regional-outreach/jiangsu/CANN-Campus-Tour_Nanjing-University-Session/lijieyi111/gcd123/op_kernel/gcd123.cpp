/**
 * Gcd123 Ascend C kernel.
 *
 * The operator consumes two float16 tensors with rank 4 and ND format.
 * Both inputs are broadcast to the output shape.  The implementation is a
 * scalar gather kernel: every AI vector core owns a contiguous range of the
 * output and walks the four-dimensional coordinate space, so arbitrary
 * broadcast combinations (including leading dimensions of size 1) are
 * handled without a separate broadcast buffer.
 *
 * float16 values are converted through their bit representation, which
 * avoids dependence on a float->integer cast instruction.  Input magnitudes
 * are truncated to integers and the Euclidean algorithm is applied.
 */

#include "kernel_operator.h"
#include "gcd123_tiling.h"

namespace {

constexpr uint32_t FP16_EXP_MASK = 0x7C00U;
constexpr uint32_t FP16_FRAC_MASK = 0x03FFU;
constexpr uint32_t FP16_EXP_SHIFT = 10U;
constexpr uint32_t FP16_INF_BITS = 0x7C00U;

/**
 * Return floor(abs(value)) for a finite float16 value represented by bits.
 * Subnormal values, infinity and NaN are mapped to zero.  The sign bit is
 * deliberately ignored because Gcd is defined on absolute values.
 */
__aicore__ inline uint32_t Fp16BitsToInteger(uint16_t bits)
{
    uint32_t exponentField = (static_cast<uint32_t>(bits) & FP16_EXP_MASK) >> FP16_EXP_SHIFT;
    if (exponentField == 0U || exponentField == 0x1FU) {
        return 0U;
    }

    uint32_t significand = 0x400U | (static_cast<uint32_t>(bits) & FP16_FRAC_MASK);
    int32_t exponent = static_cast<int32_t>(exponentField) - 15;
    if (exponent >= 10) {
        return significand << static_cast<uint32_t>(exponent - 10);
    }
    if (exponent >= 0) {
        return significand >> static_cast<uint32_t>(10 - exponent);
    }
    return 0U;
}

/**
 * Convert a non-negative integer to IEEE-754 binary16 bits using
 * round-to-nearest-even.  Gcd results are at most 65504, so overflow only
 * occurs for defensive calls with a larger argument.
 */
__aicore__ inline uint16_t IntegerToFp16Bits(uint32_t value)
{
    if (value == 0U) {
        return 0U;
    }

    uint32_t msb = 0U;
    for (uint32_t probe = value; probe > 1U; probe >>= 1U) {
        ++msb;
    }

    uint32_t exponent = msb + 15U;
    uint32_t significand = 0U;
    if (msb <= 10U) {
        significand = value << (10U - msb);
    } else {
        uint32_t shift = msb - 10U;
        significand = value >> shift;
        uint32_t remainder = value & ((1U << shift) - 1U);
        uint32_t halfway = 1U << (shift - 1U);
        if (remainder > halfway || (remainder == halfway && (significand & 1U) != 0U)) {
            ++significand;
        }
        if (significand == 0x800U) {
            significand >>= 1U;
            ++exponent;
        }
    }

    if (exponent >= 0x1FU) {
        return static_cast<uint16_t>(FP16_INF_BITS);
    }
    return static_cast<uint16_t>((exponent << FP16_EXP_SHIFT) | (significand & FP16_FRAC_MASK));
}

__aicore__ inline uint32_t GcdU32(uint32_t lhs, uint32_t rhs)
{
    while (rhs != 0U) {
        uint32_t remainder = lhs % rhs;
        lhs = rhs;
        rhs = remainder;
    }
    return lhs;
}

class KernelGcd123 {
public:
    __aicore__ inline KernelGcd123()
    {
        tiling_.totalNum = 0;
        tiling_.blockDim = 1U;
        tiling_.reserved = 0U;
    }

    __aicore__ inline void Init(GM_ADDR self, GM_ADDR other, GM_ADDR out,
                                const Gcd123TilingData* tilingData)
    {
        if (tilingData == nullptr) {
            tiling_.totalNum = 0;
            return;
        }
        tiling_ = *tilingData;

        selfGm_.SetGlobalBuffer(reinterpret_cast<__gm__ uint16_t*>(self));
        otherGm_.SetGlobalBuffer(reinterpret_cast<__gm__ uint16_t*>(other));
        outGm_.SetGlobalBuffer(reinterpret_cast<__gm__ uint16_t*>(out));
    }

    __aicore__ inline void Process()
    {
        const int64_t totalNum = tiling_.totalNum;
        if (totalNum <= 0) {
            return;
        }
        for (int32_t i = 0; i < GCD123_RANK; ++i) {
            if (tiling_.outputDims[i] <= 0) {
                return;
            }
        }

        int64_t blockNum = static_cast<int64_t>(AscendC::GetBlockNum());
        if (blockNum <= 0) {
            return;
        }
        int64_t blockIdx = static_cast<int64_t>(AscendC::GetBlockIdx());

        // Balanced partition of the contiguous output range.  Computing the
        // remainder this way also works when totalNum is smaller than blockNum.
        const int64_t baseLength = totalNum / blockNum;
        const int64_t extraBlocks = totalNum % blockNum;
        const int64_t begin = blockIdx * baseLength + (blockIdx < extraBlocks ? blockIdx : extraBlocks);
        const int64_t end = begin + baseLength + (blockIdx < extraBlocks ? 1 : 0);
        if (begin >= end) {
            return;
        }

        int64_t coords[GCD123_RANK] = {0, 0, 0, 0};
        int64_t remainder = begin;
        for (int32_t i = GCD123_RANK - 1; i >= 0; --i) {
            coords[i] = remainder % tiling_.outputDims[i];
            remainder /= tiling_.outputDims[i];
        }

        int64_t selfOffset = 0;
        int64_t otherOffset = 0;
        for (int32_t i = 0; i < GCD123_RANK; ++i) {
            selfOffset += coords[i] * tiling_.selfStrides[i];
            otherOffset += coords[i] * tiling_.otherStrides[i];
        }

        for (int64_t linear = begin; linear < end; ++linear) {
            uint32_t lhs = Fp16BitsToInteger(selfGm_.GetValue(static_cast<uint64_t>(selfOffset)));
            uint32_t rhs = Fp16BitsToInteger(otherGm_.GetValue(static_cast<uint64_t>(otherOffset)));
            outGm_.SetValue(static_cast<uint64_t>(linear), IntegerToFp16Bits(GcdU32(lhs, rhs)));

            if (linear + 1 >= end) {
                break;
            }
            // Advance the rank-4 coordinate and update the two input offsets
            // incrementally.  This avoids divisions in the element loop.
            for (int32_t dim = GCD123_RANK - 1; dim >= 0; --dim) {
                ++coords[dim];
                selfOffset += tiling_.selfStrides[dim];
                otherOffset += tiling_.otherStrides[dim];
                if (coords[dim] < tiling_.outputDims[dim]) {
                    break;
                }
                selfOffset -= tiling_.outputDims[dim] * tiling_.selfStrides[dim];
                otherOffset -= tiling_.outputDims[dim] * tiling_.otherStrides[dim];
                coords[dim] = 0;
            }
        }
    }

private:
    Gcd123TilingData tiling_;
    AscendC::GlobalTensor<uint16_t> selfGm_;
    AscendC::GlobalTensor<uint16_t> otherGm_;
    AscendC::GlobalTensor<uint16_t> outGm_;
};

} // namespace

extern "C" __global__ __aicore__ void gcd123(GM_ADDR self, GM_ADDR other, GM_ADDR out,
                                             GM_ADDR workspace, GM_ADDR tiling)
{
    (void)workspace;
    REGISTER_TILING_DEFAULT(Gcd123TilingData);
    GET_TILING_DATA(tilingData, tiling);
    KernelGcd123 op;
    op.Init(self, other, out, &tilingData);
    op.Process();
}
