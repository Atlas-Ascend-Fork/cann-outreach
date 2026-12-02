#include "kernel_operator.h"
#include "../op_host/gcd123_tiling.h"

using namespace AscendC;

namespace {
constexpr uint32_t DIM_NUM = 4;   // 4 维 [N4, N3, N2, N1]

// 欧几里得算法求整数最大公约数（fp16 中存储的整数值）
__aicore__ inline int32_t GcdInt(int32_t a, int32_t b) {
    if (a < 0) a = -a;
    if (b < 0) b = -b;
    while (b != 0) {
        int32_t t = a % b;
        a = b;
        b = t;
    }
    return a;
}
}  // namespace

class KernelGcd {
 public:
    __aicore__ inline KernelGcd() {}
    __aicore__ inline void Init(GM_ADDR self, GM_ADDR other, GM_ADDR out,
                                Gcd123TilingData *tiling) {
        selfGm_.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(self));
        otherGm_.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(other));
        outGm_.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(out));
        totalLen_ = tiling->totalLen;
        for (uint32_t i = 0; i < DIM_NUM; ++i) {
            selfShape_[i] = tiling->selfShape[i];
            otherShape_[i] = tiling->otherShape[i];
            selfStride_[i] = tiling->selfStride[i];
            otherStride_[i] = tiling->otherStride[i];
            outShape_[i] = tiling->outShape[i];
        }
        // 输出各维步长（用于扁平下标 -> 4 维下标分解）
        outDims_[0] = outShape_[1] * outShape_[2] * outShape_[3];
        outDims_[1] = outShape_[2] * outShape_[3];
        outDims_[2] = outShape_[3];
        outDims_[3] = 1;
    }

    __aicore__ inline void Process() {
        uint32_t blockNum = GetBlockNum();
        uint32_t blockIdx = GetBlockIdx();
        // 按 block 均分输出元素，逐元素广播寻址后计算 gcd
        for (uint32_t idx = blockIdx; idx < totalLen_; idx += blockNum) {
            uint32_t selfOffset = 0;
            uint32_t otherOffset = 0;
            uint32_t remain = idx;
            for (uint32_t d = 0; d < DIM_NUM; ++d) {
                uint32_t coord = (outDims_[d] == 0) ? 0 : (remain / outDims_[d]);
                remain -= coord * outDims_[d];
                selfOffset += coord * selfStride_[d];
                otherOffset += coord * otherStride_[d];
            }
            half a = selfGm_.GetValue(selfOffset);
            half b = otherGm_.GetValue(otherOffset);
            int32_t ia = static_cast<int32_t>(static_cast<float>(a));
            int32_t ib = static_cast<int32_t>(static_cast<float>(b));
            int32_t g = GcdInt(ia, ib);
            outGm_.SetValue(idx, static_cast<half>(static_cast<float>(g)));
        }
    }

 private:
    GlobalTensor<half> selfGm_;
    GlobalTensor<half> otherGm_;
    GlobalTensor<half> outGm_;
    uint32_t totalLen_ = 0;
    uint32_t selfShape_[DIM_NUM] = {0};
    uint32_t otherShape_[DIM_NUM] = {0};
    uint32_t selfStride_[DIM_NUM] = {0};
    uint32_t otherStride_[DIM_NUM] = {0};
    uint32_t outShape_[DIM_NUM] = {0};
    uint32_t outDims_[DIM_NUM] = {0};
};

extern "C" __global__ __aicore__ void gcd123(GM_ADDR self, GM_ADDR other,
                                             GM_ADDR out, GM_ADDR workspace,
                                             GM_ADDR tiling) {
    Gcd123TilingData tilingData;
    GET_TILING_DATA_WITH_STRUCT(Gcd123TilingData, tilingData, tiling);
    KernelGcd op;
    op.Init(self, other, out, &tilingData);
    op.Process();
}
