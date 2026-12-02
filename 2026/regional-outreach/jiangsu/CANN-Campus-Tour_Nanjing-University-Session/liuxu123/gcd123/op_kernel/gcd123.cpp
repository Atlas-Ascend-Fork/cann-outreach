/**
 * @file gcd123.cpp
 *
 * AscendC kernel of the gcd123 operator.
 *
 * Computes element-wise, over a 4-D ND broadcast:
 *   out[i] = gcd(round(|self[i]|), round(|other[i]|))
 *
 * float16 values are rounded to non-negative integers and reduced with the
 * Euclidean algorithm; the integer result is written back as float16.
 * gcd(0, a) == |a|, gcd(0, 0) == 0. NaN is treated as 0 and +/-Inf is
 * clamped to the largest exactly representable float16 integer (65504).
 *
 * The flattened output range is split across AI cores. Each core receives a
 * range aligned to 32 float16 elements (64 bytes) so that scalar GM writes
 * from different cores never share a DataCache line.
 */
#include <cstdint>

#include "kernel_operator.h"

#include "../op_host/gcd123_tiling.h"

namespace {

constexpr uint64_t GCD123_CACHE_LINE_ELEMS = 32;  // 64 bytes / sizeof(half)
constexpr int32_t GCD123_DIM_NUM = 4;

__aicore__ inline uint32_t HalfToAbsInt(half value)
{
    const float fv = static_cast<float>(value);
    if (fv != fv) {
        return 0;  // NaN -> 0
    }
    float mag = (fv >= 0.0f) ? fv : -fv;
    if (mag > 65504.0f) {
        return 65504;  // +/-Inf (and oversized values) -> clamp
    }
    // round half away from zero; the value is already non-negative
    return static_cast<uint32_t>(mag + 0.5f);
}

__aicore__ inline uint32_t EuclidGcd(uint32_t a, uint32_t b)
{
    while (b != 0) {
        const uint32_t r = a % b;
        a = b;
        b = r;
    }
    return a;
}

// Row-major strides of a 4-D shape.
__aicore__ inline void FillStrides(const uint32_t n[GCD123_DIM_NUM],
                                   uint64_t stride[GCD123_DIM_NUM])
{
    stride[3] = 1;
    stride[2] = static_cast<uint64_t>(n[3]);
    stride[1] = stride[2] * static_cast<uint64_t>(n[2]);
    stride[0] = stride[1] * static_cast<uint64_t>(n[1]);
}

class KernelGcd123 {
public:
    __aicore__ inline void Init(__gm__ uint8_t *self, __gm__ uint8_t *other,
                                __gm__ uint8_t *out,
                                const Gcd123TilingData &tiling)
    {
        const uint32_t selfN[GCD123_DIM_NUM] = {
            tiling.selfN4, tiling.selfN3, tiling.selfN2, tiling.selfN1};
        const uint32_t otherN[GCD123_DIM_NUM] = {
            tiling.otherN4, tiling.otherN3, tiling.otherN2, tiling.otherN1};
        const uint32_t outN[GCD123_DIM_NUM] = {
            tiling.outN4, tiling.outN3, tiling.outN2, tiling.outN1};

        for (int32_t d = 0; d < GCD123_DIM_NUM; ++d) {
            selfN_[d] = selfN[d];
            otherN_[d] = otherN[d];
        }
        FillStrides(selfN, selfStride_);
        FillStrides(otherN, otherStride_);
        FillStrides(outN, outStride_);

        const uint64_t blockNum = static_cast<uint64_t>(AscendC::GetBlockNum());
        const uint64_t blockIdx = static_cast<uint64_t>(AscendC::GetBlockIdx());
        uint64_t blockLength =
            (tiling.totalLength + blockNum - 1) / blockNum;
        blockLength =
            ((blockLength + GCD123_CACHE_LINE_ELEMS - 1) /
             GCD123_CACHE_LINE_ELEMS) * GCD123_CACHE_LINE_ELEMS;

        blockStart_ = blockIdx * blockLength;
        blockEnd_ = blockStart_ + blockLength;
        if (blockStart_ > tiling.totalLength) {
            blockStart_ = tiling.totalLength;
        }
        if (blockEnd_ > tiling.totalLength) {
            blockEnd_ = tiling.totalLength;
        }

        selfGm_.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(self));
        otherGm_.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(other));
        outGm_.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(out));
    }

    __aicore__ inline void Process()
    {
        for (uint64_t lin = blockStart_; lin < blockEnd_; ++lin) {
            // Linear output index -> 4-D output indices.
            uint64_t idx[GCD123_DIM_NUM];
            uint64_t rest = lin;
#pragma unroll
            for (int32_t d = 0; d < GCD123_DIM_NUM; ++d) {
                idx[d] = rest / outStride_[d];
                rest %= outStride_[d];
            }

            // Broadcast mapping: a dimension of size 1 always maps to index 0.
            uint64_t selfIdx = 0;
            uint64_t otherIdx = 0;
#pragma unroll
            for (int32_t d = 0; d < GCD123_DIM_NUM; ++d) {
                if (selfN_[d] > 1) {
                    selfIdx += idx[d] * selfStride_[d];
                }
                if (otherN_[d] > 1) {
                    otherIdx += idx[d] * otherStride_[d];
                }
            }

            const uint32_t a = HalfToAbsInt(selfGm_.GetValue(selfIdx));
            const uint32_t b = HalfToAbsInt(otherGm_.GetValue(otherIdx));
            outGm_.SetValue(lin, static_cast<half>(EuclidGcd(a, b)));
        }
    }

private:
    uint32_t selfN_[GCD123_DIM_NUM];
    uint32_t otherN_[GCD123_DIM_NUM];
    uint64_t selfStride_[GCD123_DIM_NUM];
    uint64_t otherStride_[GCD123_DIM_NUM];
    uint64_t outStride_[GCD123_DIM_NUM];
    uint64_t blockStart_ = 0;
    uint64_t blockEnd_ = 0;

    AscendC::GlobalTensor<half> selfGm_;
    AscendC::GlobalTensor<half> otherGm_;
    AscendC::GlobalTensor<half> outGm_;
};

}  // namespace

extern "C" __global__ __aicore__ void gcd123(
    __gm__ uint8_t *self, __gm__ uint8_t *other, __gm__ uint8_t *out,
    __gm__ uint8_t *workspace, __gm__ uint8_t *tiling)
{
    (void)workspace;
    AscendC::InitSocState();

    REGISTER_TILING_DEFAULT(Gcd123TilingData);
    GET_TILING_DATA(tilingData, tiling);

    KernelGcd123 op;
    op.Init(self, other, out, tilingData);
    op.Process();

    AscendC::PipeBarrier<PIPE_ALL>();
}
