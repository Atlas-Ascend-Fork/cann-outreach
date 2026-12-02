#include <cstdint>

#include "kernel_operator.h"
#include "../op_host/gcd123_tiling.h"

namespace {

constexpr int32_t MAX_DIM = 4;

__aicore__ inline int32_t AbsI32(int32_t value)
{
    return value < 0 ? -value : value;
}

__aicore__ inline int32_t GcdI32(int32_t a, int32_t b)
{
    a = AbsI32(a);
    b = AbsI32(b);
    while (b != 0) {
        int32_t r = a % b;
        a = b;
        b = r;
    }
    return a;
}

class KernelGcd123 {
public:
    __aicore__ inline KernelGcd123() {}

    __aicore__ inline void Init(GM_ADDR self, GM_ADDR other, GM_ADDR out,
                                const optiling::Gcd123TilingData &tiling)
    {
        selfGm.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(self));
        otherGm.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(other));
        outGm.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(out));

        totalLength_ = tiling.totalLength;
        dimNum_ = tiling.dimNum;
        for (int32_t i = 0; i < MAX_DIM; ++i) {
            outShape_[i] = static_cast<uint32_t>(tiling.outShape[i]);
            selfStride_[i] = static_cast<uint32_t>(tiling.selfStride[i]);
            otherStride_[i] = static_cast<uint32_t>(tiling.otherStride[i]);
        }

        uint32_t blockNum = AscendC::GetBlockNum();
        blockLength_ = blockNum == 0 ? totalLength_ : (totalLength_ + blockNum - 1) / blockNum;
    }

    __aicore__ inline void Process()
    {
        uint32_t begin = AscendC::GetBlockIdx() * blockLength_;
        uint32_t end = begin + blockLength_;
        if (end > totalLength_) {
            end = totalLength_;
        }

        for (uint32_t index = begin; index < end; ++index) {
            uint32_t linear = index;
            uint32_t selfIndex = 0;
            uint32_t otherIndex = 0;

            for (int32_t d = dimNum_ - 1; d >= 0; --d) {
                uint32_t coord = linear % outShape_[d];
                linear /= outShape_[d];
                selfIndex += coord * selfStride_[d];
                otherIndex += coord * otherStride_[d];
            }

            int32_t a = static_cast<int32_t>(selfGm.GetValue(selfIndex));
            int32_t b = static_cast<int32_t>(otherGm.GetValue(otherIndex));
            outGm.SetValue(index, static_cast<half>(GcdI32(a, b)));
        }
    }

private:
    AscendC::GlobalTensor<half> selfGm;
    AscendC::GlobalTensor<half> otherGm;
    AscendC::GlobalTensor<half> outGm;

    uint32_t totalLength_ = 0;
    uint32_t blockLength_ = 0;
    uint32_t dimNum_ = 0;
    uint32_t outShape_[MAX_DIM] = {1, 1, 1, 1};
    uint32_t selfStride_[MAX_DIM] = {0, 0, 0, 0};
    uint32_t otherStride_[MAX_DIM] = {0, 0, 0, 0};
};

}  // namespace

extern "C" __global__ __aicore__ void gcd123(GM_ADDR self, GM_ADDR other, GM_ADDR out,
                                             GM_ADDR workspace, GM_ADDR tiling)
{
    GET_TILING_DATA(tiling_data, tiling);
    KernelGcd123 op;
    op.Init(self, other, out, tiling_data);
    op.Process();
}

#ifndef ASCENDC_CPU_DEBUG
void gcd123_do(uint32_t blockDim, void *l2ctrl, void *stream, uint8_t *self, uint8_t *other,
               uint8_t *out, uint8_t *workspace, uint8_t *tiling)
{
    gcd123<<<blockDim, l2ctrl, stream>>>(self, other, out, workspace, tiling);
}
#endif
